import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
import pystac_client
import planetary_computer

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
GDAL_ENV = {
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
}


def _read_band(href: str, bbox_wgs84: tuple, out_shape: tuple | None = None, nearest: bool = False):
    west, south, east, north = bbox_wgs84
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as src:
            b_native = transform_bounds("EPSG:4326", src.crs, west, south, east, north, densify_pts=21)
            win = from_bounds(*b_native, transform=src.transform)
            win = win.round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, src.width, src.height))
            if win.width < 256 or win.height < 256:
                return None

            resampling = Resampling.nearest if nearest else Resampling.bilinear
            if out_shape is not None:
                return src.read(1, window=win, out_shape=out_shape, resampling=resampling).astype(np.float32)
            return src.read(1, window=win).astype(np.float32)


def _stretch_uint8(band: np.ndarray) -> np.ndarray:
    valid = band[band > 0]
    if valid.size == 0:
        return np.zeros_like(band, dtype=np.uint8)
    lo, hi = np.percentile(valid, (2, 98))
    return np.clip((band - lo) / (hi - lo + 1e-6) * 255.0, 0, 255).astype(np.uint8)


def build_dataset(
    out_dir: Path,
    bbox: tuple = (28.90, 41.02, 29.08, 41.15),  # İstanbul Maslak-Kağıthane-Levent-Sarıyer hattı
    tile_size: int = 256,
    stride: int = 96,
    days_back: int = 365,
):
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_back)
    date_range = f"{start_dt.strftime('%Y-%m-%d')}/{end_dt.strftime('%Y-%m-%d')}"

    print("Planetary Computer'dan bulutsuz Sentinel-2 L2A görüntüsü aranıyor...")
    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": 10}},
    )
    items = sorted(list(search.items()), key=lambda it: it.properties.get("eo:cloud_cover", 100))
    if not items:
        raise RuntimeError("Belirtilen alanda bulutsuz Sentinel-2 görüntüsü bulunamadı.")

    selected = None
    for item in items[:5]:
        b04 = _read_band(item.assets["B04"].href, bbox)
        if b04 is not None and np.mean(b04 > 0) > 0.85:
            selected = (item, b04)
            break

    if selected is None:
        raise RuntimeError("Bölgeyi tam kapsayan uygun Sentinel-2 sahnesi bulunamadı.")

    item, b04 = selected
    h, w = b04.shape
    print(f"Sahne seçildi: {str(item.datetime)[:10]} | Bulut: %{item.properties.get('eo:cloud_cover', 0):.1f} | Boyut: {w}x{h} px")

    print("Bantlar okunuyor (B02, B03, B08, B11, SCL)...")
    b03 = _read_band(item.assets["B03"].href, bbox, out_shape=(h, w))
    b02 = _read_band(item.assets["B02"].href, bbox, out_shape=(h, w))
    b08 = _read_band(item.assets["B08"].href, bbox, out_shape=(h, w))
    b11 = _read_band(item.assets["B11"].href, bbox, out_shape=(h, w))
    scl = _read_band(item.assets["SCL"].href, bbox, out_shape=(h, w), nearest=True) if "SCL" in item.assets else None

    ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
    ndbi = (b11 - b08) / (b11 + b08 + 1e-6)
    ndwi = (b03 - b08) / (b03 + b08 + 1e-6)

    # Uygun Boş / Açık Alan Etiketi:
    # - Su değil (NDWI < 0.05)
    # - Yoğun beton / çatı değil (NDBI < 0.05)
    # - Yoğun orman değil (NDVI < 0.58) ve karanlık asfalt/gölge değil (NDVI > -0.02)
    is_not_water = ndwi < 0.05
    is_bare_or_open = (ndvi > -0.02) & (ndvi < 0.58) & (ndbi < 0.05)

    if scl is not None:
        # SCL 4: bitki örtüsü, SCL 5: çıplak toprak / boş alan (bulut, su, gölge hariç)
        valid_scl = np.isin(scl.astype(np.int32), [4, 5])
        suitable_mask = (is_not_water & is_bare_or_open & valid_scl).astype(np.uint8) * 255
    else:
        suitable_mask = (is_not_water & is_bare_or_open).astype(np.uint8) * 255

    rgb = np.stack([_stretch_uint8(b04), _stretch_uint8(b03), _stretch_uint8(b02)], axis=-1)

    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # Eski karoları temizle
    for old in list(img_dir.glob("*.png")) + list(mask_dir.glob("*.png")):
        old.unlink()

    saved = 0
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            rgb_tile = rgb[y : y + tile_size, x : x + tile_size]
            mask_tile = suitable_mask[y : y + tile_size, x : x + tile_size]

            # Siyah boşluk içeren veya tamamen tek sınıf (bilgisiz) karoları ele
            nodata_ratio = np.mean(rgb_tile.sum(axis=-1) == 0)
            pos_ratio = np.mean(mask_tile > 0)
            if nodata_ratio > 0.05 or pos_ratio < 0.03 or pos_ratio > 0.95:
                continue

            Image.fromarray(rgb_tile).save(img_dir / f"ist_{saved:04d}.png")
            Image.fromarray(mask_tile).save(mask_dir / f"ist_{saved:04d}.png")
            saved += 1

    print(f"Tamamlandı! {saved} adet gerçek 256x256 İstanbul Sentinel-2 eğitim karosu üretildi: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gerçek Sentinel-2 İstanbul Boş Alan Segmentasyon Veri Seti Üret")
    parser.add_argument("--out-dir", type=Path, default=Path("data/seg_real"))
    parser.add_argument("--stride", type=int, default=96)
    args = parser.parse_args()
    build_dataset(args.out_dir, stride=args.stride)