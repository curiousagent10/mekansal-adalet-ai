import argparse
from pathlib import Path
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
import torch
import segmentation_models_pytorch as smp
import geopandas as gpd
from rasterio.mask import mask as rasterio_mask
from shapely.geometry import Point


def create_demo_geotiff(out_path: Path):
    """İTÜ Maslak çevresi için coğrafi referanslı örnek RGB GeoTIFF üretir."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 512, 512
    rng = np.random.default_rng(123)
    rgb = rng.integers(85, 140, size=(3, h, w), dtype=np.uint8)

    for _ in range(14):
        bh, bw = rng.integers(40, 110, size=2)
        y = rng.integers(0, h - bh)
        x = rng.integers(0, w - bw)
        rgb[0, y : y + bh, x : x + bw] = rng.integers(145, 185)
        rgb[1, y : y + bh, x : x + bw] = rng.integers(160, 205)
        rgb[2, y : y + bh, x : x + bw] = rng.integers(85, 120)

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


def _infer_array(rgb: np.ndarray, model_path: Path, tile_size: int = 256) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    mx = np.percentile(rgb, 99) if rgb.max() > 255 else 255.0
    rgb_norm = np.clip(rgb / (mx + 1e-6), 0.0, 1.0)
    _, H, W = rgb_norm.shape
    prob_map = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for y in range(0, H, tile_size):
            for x in range(0, W, tile_size):
                y_end = min(y + tile_size, H)
                x_end = min(x + tile_size, W)
                patch = np.zeros((3, tile_size, tile_size), dtype=np.float32)
                patch[:, : y_end - y, : x_end - x] = rgb_norm[:, y:y_end, x:x_end]

                tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

                prob_map[y:y_end, x:x_end] = pred[: y_end - y, : x_end - x]

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return prob_map


def predict_geotiff_bytes(
    rgb_tif_bytes: bytes,
    model_path: Path = Path("models/best_unet_real.pth"),
    tile_size: int = 256,
) -> bytes:
    """Streamlit için bellek içi Sentinel-2 RGB GeoTIFF baytlarından AI maskesi (.tif baytları) üretir."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    with MemoryFile(rgb_tif_bytes) as mem_in:
        with mem_in.open() as src:
            profile = src.profile.copy()
            rgb = src.read([1, 2, 3]).astype(np.float32)

    prob_map = _infer_array(rgb, model_path, tile_size=tile_size)

    profile.update(dtype="float32", count=1, compress="lzw")
    with MemoryFile() as mem_out:
        with mem_out.open(**profile) as dst:
            dst.write(prob_map, 1)
        return mem_out.read()


def run_inference(input_tif: Path, model_path: Path, output_tif: Path, tile_size: int = 256):
    with rasterio.open(input_tif) as src:
        profile = src.profile.copy()
        rgb = src.read([1, 2, 3]).astype(np.float32)

    prob_map = _infer_array(rgb, model_path, tile_size=tile_size)

    output_tif.parent.mkdir(parents=True, exist_ok=True)
    profile.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(prob_map, 1)

    print(f"AI Uygun Boş Alan Maskesi kaydedildi: {output_tif}")
def snap_cells_to_best_open_pixel(
    sites_utm: gpd.GeoDataFrame,
    ai_mask_bytes: bytes | None,
) -> list[Point]:
    """
    Her önerilen ızgara karesi içinde AI boş alan olasılığının en yüksek olduğu
    pikseli bulup WGS84 (EPSG:4326) nokta listesi döndürür.
    """
    if ai_mask_bytes is None or len(sites_utm) == 0:
        return list(sites_utm.geometry.centroid.to_crs(epsg=4326))

    pts_src_crs = []
    with MemoryFile(ai_mask_bytes) as mem:
        with mem.open() as src:
            sites_ras = sites_utm.to_crs(src.crs)
            for geom in sites_ras.geometry:
                try:
                    out_img, out_tr = rasterio_mask(
                        src, [geom], crop=True, filled=True, nodata=-1.0
                    )
                    arr = out_img[0]
                    if arr.size > 0 and float(arr.max()) > 0.05:
                        r, c = np.unravel_index(int(np.argmax(arr)), arr.shape)
                        x, y = rasterio.transform.xy(out_tr, r, c)
                        pts_src_crs.append(Point(x, y))
                    else:
                        pts_src_crs.append(geom.centroid)
                except Exception:
                    pts_src_crs.append(geom.centroid)
            src_crs = src.crs

    return list(gpd.GeoSeries(pts_src_crs, crs=src_crs).to_crs(epsg=4326))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eğitilmiş U-Net ile GeoTIFF Uygun Alan Maskesi Üret")
    parser.add_argument("--input-tif", type=Path, default=Path("outputs/satellite/rgb.tif"))
    parser.add_argument("--model", type=Path, default=Path("models/best_unet_real.pth"))
    parser.add_argument("--output-tif", type=Path, default=Path("outputs/ai_uygun_alan.tif"))
    parser.add_argument("--demo-geotiff", action="store_true")
    args = parser.parse_args()

    if args.demo_geotiff:
        create_demo_geotiff(args.input_tif)

    run_inference(args.input_tif, args.model, args.output_tif)