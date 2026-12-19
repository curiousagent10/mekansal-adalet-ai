import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
import segmentation_models_pytorch as smp
from tqdm import tqdm


def read_rgb_image(path: Path) -> np.ndarray:
    """GeoTIFF (.tif) veya standart (.png/.jpg) görüntüyü HxWx3 uint8 olarak okur."""
    if path.suffix.lower() in (".tif", ".tiff"):
        with rasterio.open(path) as src:
            arr = src.read([1, 2, 3]).transpose(1, 2, 0).astype(np.float32)
            mx = np.percentile(arr, 99) if arr.max() > 255 else 255.0
            arr = np.clip(arr / (mx + 1e-6) * 255.0, 0, 255).astype(np.uint8)
            return arr
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_binary_mask(path: Path) -> np.ndarray:
    """Maskeyi HxW float32 (0.0 veya 1.0) olarak okur."""
    if path.suffix.lower() in (".tif", ".tiff"):
        with rasterio.open(path) as src:
            m = src.read(1)
    else:
        m = np.array(Image.open(path).convert("L"))
    return (m > 0).astype(np.float32)


class SatelliteSegDataset(Dataset):
    def __init__(self, img_dir: Path, mask_dir: Path, transform=None):
        self.img_paths = sorted(
            [p for p in img_dir.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg")]
        )
        self.mask_dir = mask_dir
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_dir / img_path.name
        if not mask_path.exists():
            mask_path = self.mask_dir / f"{img_path.stem}.png"

        image = read_rgb_image(img_path)
        mask = read_binary_mask(mask_path)

        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]

        img_t = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()
        return img_t, mask_t


def create_demo_dataset(base_dir: Path, num_samples: int = 80, tile_size: int = 256):
    """Gerçek veri seti indirmeden GPU eğitim hattını test etmek için sentetik uydu karoları üretir."""
    img_dir = base_dir / "images"
    mask_dir = base_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    for i in range(num_samples):
        # Gri/kahverengi yoğun kentsel doku arka planı
        img = rng.integers(85, 145, size=(tile_size, tile_size, 3), dtype=np.uint8)
        mask = np.zeros((tile_size, tile_size), dtype=np.uint8)

        # Uygun boş/toprak/yeşil parseller (açık kahverengi-yeşil bloklar)
        for _ in range(rng.integers(2, 5)):
            h, w = rng.integers(32, 96, size=2)
            y = rng.integers(0, tile_size - h)
            x = rng.integers(0, tile_size - w)
            img[y : y + h, x : x + w, 0] = rng.integers(140, 185)
            img[y : y + h, x : x + w, 1] = rng.integers(155, 205)
            img[y : y + h, x : x + w, 2] = rng.integers(80, 125)
            mask[y : y + h, x : x + w] = 255

        Image.fromarray(img).save(img_dir / f"tile_{i:03d}.png")
        Image.fromarray(mask).save(mask_dir / f"tile_{i:03d}.png")

    print(f"[Demo] {num_samples} sentetik karo oluşturuldu: {base_dir}")


def compute_iou(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> float:
    preds = (torch.sigmoid(logits) > thresh).float()
    inter = (preds * targets).sum().item()
    union = ((preds + targets) > 0).float().sum().item()
    return inter / (union + 1e-6)


def train(data_dir: Path, out_model: Path, epochs: int = 10, batch_size: int = 16, lr: float = 3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim cihazı: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    train_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ])

    full_ds = SatelliteSegDataset(data_dir / "images", data_dir / "masks", transform=train_tf)
    if len(full_ds) == 0:
        raise RuntimeError(f"'{data_dir / 'images'}' klasöründe görüntü bulunamadı.")

    val_len = max(1, int(len(full_ds) * 0.2))
    train_len = len(full_ds) - val_len
    train_ds, val_ds = random_split(full_ds, [train_len, val_len])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(device)

    bce = nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_model.parent.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = 0.5 * bce(logits, masks) + 0.5 * dice(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        model.eval()
        val_ious = []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(imgs)
                val_ious.append(compute_iou(logits, masks))

        mean_iou = float(np.mean(val_ious))
        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss / len(train_loader):.4f} | Val IoU: {mean_iou:.4f}")

        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(model.state_dict(), out_model)

    print(f"Eğitim tamamlandı. En iyi model kaydedildi: {out_model} (Val IoU: {best_iou:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uydu Uygun Boş Alan Segmentasyon Eğitimi")
    parser.add_argument("--data-dir", type=Path, default=Path("data/seg"))
    parser.add_argument("--out-model", type=Path, default=Path("models/best_unet.pth"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--demo", action="store_true", help="Sentetik veriyle hızlı GPU testi çalıştırır")
    args = parser.parse_args()

    if args.demo:
        args.data_dir = Path("data/seg_demo")
        create_demo_dataset(args.data_dir)

    train(args.data_dir, args.out_model, epochs=args.epochs, batch_size=args.batch_size)