import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp


class MultispectralParcelNet(nn.Module):
    """
    5 bantlı (B04, B03, B02, B08, B11) girişten anlık NDVI/NDBI/NDWI üretir;
    UnetPlusPlus derin bağlamını tam çözünürlüklü (1x) kenar dalıyla birleştirir.
    """
    def __init__(self, in_channels: int = 5):
        super().__init__()
        self.in_channels = in_channels
        eff_channels = 8 if in_channels == 5 else in_channels

        self.backbone = smp.UnetPlusPlus(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=eff_channels,
            classes=16,
        )
        self.fullres_branch = nn.Sequential(
            nn.Conv2d(eff_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def _enrich_channels(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 5:
            return x
        # FP16 taşmasını önlemek için indeks oranlarını float32 hesapla
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            b04 = xf[:, 0:1]
            b03 = xf[:, 1:2]
            b08 = xf[:, 3:4]
            b11 = xf[:, 4:5]
            ndvi = torch.clamp((b08 - b04) / (b08 + b04 + 1e-4), -1.0, 1.0)
            ndbi = torch.clamp((b11 - b08) / (b11 + b08 + 1e-4), -1.0, 1.0)
            ndwi = torch.clamp((b03 - b08) / (b03 + b08 + 1e-4), -1.0, 1.0)
            return torch.cat([xf, ndvi, ndbi, ndwi], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self._enrich_channels(x)
        feat_deep = self.backbone(x_in)
        feat_fine = self.fullres_branch(x_in)
        return self.head(torch.cat([feat_deep, feat_fine], dim=1))


class MultispectralSegDataset(Dataset):
    def __init__(self, img_paths: list[Path], mask_dir: Path, augment: bool = False):
        self.img_paths = img_paths
        self.mask_dir = mask_dir
        self.augment = augment

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_path = self.img_paths[idx]
        if img_path.suffix == ".npy":
            img = np.load(img_path).astype(np.float32)  # (C, H, W)
        else:
            arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            img = np.transpose(arr, (2, 0, 1))

        mask_path = self.mask_dir / f"{img_path.stem}.png"
        mask = (np.array(Image.open(mask_path).convert("L"), dtype=np.float32) > 127).astype(np.float32)

        if self.augment:
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()

        return torch.from_numpy(img), torch.from_numpy(mask).unsqueeze(0)


def train(data_dir: Path, out_model: Path, epochs: int = 40, batch_size: int = 16, lr: float = 5e-4):
    img_dir = data_dir / "images"
    mask_dir = data_dir / "masks"

    img_paths = sorted(list(img_dir.glob("*.npy")) + list(img_dir.glob("*.png")))
    if not img_paths:
        raise FileNotFoundError(f"Eğitim görüntüsü bulunamadı: {img_dir}")

    sample_in = np.load(img_paths[0]) if img_paths[0].suffix == ".npy" else np.zeros((3, 256, 256))
    in_channels = int(sample_in.shape[0])

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(img_paths))
    val_size = max(1, int(len(img_paths) * 0.15))
    val_paths = [img_paths[i] for i in indices[:val_size]]
    train_paths = [img_paths[i] for i in indices[val_size:]]

    train_loader = DataLoader(
        MultispectralSegDataset(train_paths, mask_dir, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        MultispectralSegDataset(val_paths, mask_dir, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} | Kanal: {in_channels} -> +3 İndeks | Eğitim: {len(train_paths)} | Doğrulama: {len(val_paths)}")

    model = MultispectralParcelNet(in_channels=in_channels).to(device)

    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(mode="binary")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_iou = -1.0
    out_model.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        scheduler.step()

        model.eval()
        total_inter = 0.0
        total_union = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(imgs)
                preds = (torch.sigmoid(logits) > 0.5).float()
                total_inter += (preds * masks).sum().item()
                total_union += ((preds + masks) > 0).float().sum().item()

        global_iou = total_inter / (total_union + 1e-6)
        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss / len(train_loader):.4f} | Val IoU: {global_iou:.4f}")

        if global_iou > best_iou:
            best_iou = global_iou
            torch.save(model.state_dict(), out_model)

    print(f"\nEğitim tamamlandı! En iyi Val IoU: {best_iou:.4f} -> {out_model.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5 Bantlı + Tam Çözünürlüklü Multispektral Segmentasyon Eğitimi")
    parser.add_argument("--data-dir", type=Path, default=Path("data/seg_ms"))
    parser.add_argument("--out-model", type=Path, default=Path("models/best_unet_5band.pth"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    train(args.data_dir, args.out_model, epochs=args.epochs, batch_size=args.batch_size)