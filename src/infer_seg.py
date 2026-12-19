import argparse
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_bounds
import torch
import segmentation_models_pytorch as smp


def create_demo_geotiff(out_path: Path):
    """İTÜ Maslak çevresi için coğrafi referanslı örnek RGB GeoTIFF üretir."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 512, 512
    rng = np.random.default_rng(123)
    rgb = rng.integers(85, 140, size=(3, h, w), dtype=np.uint8)

    # Kampüsün farklı bölgelerine uygun boş alan blokları yerleştir
    for _ in range(14):
        bh, bw = rng.integers(40, 110, size=2)
        y = rng.integers(0, h - bh)
        x = rng.integers(0, w - bw)
        rgb[0, y : y + bh, x : x + bw] = rng.integers(145, 185)
        rgb[1, y : y + bh, x : x + bw] = rng.integers(160, 205)
        rgb[2, y : y + bh, x : x + bw] = rng.integers(85, 120)

    # İTÜ Ayazağa / Maslak yaklaşık WGS84 sınırları
    transform = from_bounds(29.010, 41.095, 29.040, 41.118, w, h)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(rgb)
    print(f"[Demo] Örnek coğrafi referanslı uydu görüntüsü üretildi: {out_path}")


def run_inference(input_tif: Path, model_path: Path, output_tif: Path, tile_size: int = 256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    with rasterio.open(input_tif) as src:
        profile = src.profile.copy()
        rgb = src.read([1, 2, 3]).astype(np.float32)
        mx = np.percentile(rgb, 99) if rgb.max() > 255 else 255.0
        rgb = np.clip(rgb / (mx + 1e-6), 0.0, 1.0)
        _, H, W = rgb.shape

    prob_map = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for y in range(0, H, tile_size):
            for x in range(0, W, tile_size):
                y_end = min(y + tile_size, H)
                x_end = min(x + tile_size, W)
                patch = np.zeros((3, tile_size, tile_size), dtype=np.float32)
                patch[:, : y_end - y, : x_end - x] = rgb[:, y:y_end, x:x_end]

                tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

                prob_map[y:y_end, x:x_end] = pred[: y_end - y, : x_end - x]

    output_tif.parent.mkdir(parents=True, exist_ok=True)
    profile.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(prob_map, 1)

    print(f"AI Uygun Boş Alan Maskesi kaydedildi: {output_tif}")
    print("Bu .tif dosyasını Streamlit sol panelindeki 'Uygun Boş Alan - AI Maskesi (.tif)' alanına yükleyebilirsin.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eğitilmiş U-Net ile GeoTIFF Uygun Alan Maskesi Üret")
    parser.add_argument("--input-tif", type=Path, default=Path("data/demo_itu_rgb.tif"))
    parser.add_argument("--model", type=Path, default=Path("models/best_unet.pth"))
    parser.add_argument("--output-tif", type=Path, default=Path("outputs/ai_uygun_alan.tif"))
    parser.add_argument("--demo-geotiff", action="store_true", help="Test için İTÜ koordinatlı örnek GeoTIFF üretir")
    args = parser.parse_args()

    if args.demo_geotiff:
        create_demo_geotiff(args.input_tif)

    run_inference(args.input_tif, args.model, args.output_tif)