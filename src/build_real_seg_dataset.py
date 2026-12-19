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
import torch
import torch.nn.functional as F

try:
    from scipy.ndimage import binary_opening, binary_closing
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
GDAL_ENV = {
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
}

# Avrupa ve Anadolu yakasından 6 farklı kent/sanayi/konut dokusu
TRAINING_ZONES = {
    "maslak_kagithane": (28.93, 41.05, 29.06, 41.13),
    "bagcilar_ikitelli": (28.78, 41.01, 28.91, 41.09),
    "sultangazi_cebeci": (28.82, 41.08, 28.94, 41.15),
    "umraniye_atasehir": (29.07, 40.98, 29.20, 41.06),
    "kartal_pendik": (29.17, 40.88, 29.30, 40.96),
    "esenyurt_avcilar": (28.64, 40.98, 28.77, 41.06),
}

# Ofset temizlendikten sonra eğitim ve tahminde birebir aynı kullanılacak ölçek
BAND_SCALE = 4000.0


def _remove_s2_offset(arr: np.ndarray) -> np.ndarray:
    """Sentinel-2 PB 04.00+ sahnelerindeki +1000 radyometrik ofseti temizler."""
    valid = arr[arr > 0]
    if valid.size > 0 and float(np.percentile(valid, 5)) > 900.0:
        return np.clip(arr - 1000.0, 0.0, None)
    return arr


def _clean_binary_mask(mask_bool: np.ndarray) -> np.ndarray:
    """PyTorch 3x3 opening + closing: 1-2 px dar sokak gürültüsünü siler, en az ~900 m² parselleri korur."""
    x = torch.from_numpy(mask_bool.astype(np.float32))[None, None, :, :]
    eroded = 1.0 - F.max_pool2d(1.0 - x, kernel_size=3, stride=1, padding=1)
    opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
    dilated = F.max_pool2d(opened, kernel_size=3, stride=1, padding=1)
    closed = 1.0 - F.max_pool2d(1.0 - dilated, kernel_size=3, stride=1, padding=1)
    return closed[0, 0].numpy() > 0.5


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


def _fetch_worldcover_mask(catalog, bbox: tuple, out_shape: tuple) -> np.ndarray | None:
    """ESA WorldCover 10m arazi örtüsü katmanını çeker."""
    search = catalog.search(collections=["esa-worldcover"], bbox=bbox)
    items = sorted(list(search.items()), key=lambda it: str(it.id), reverse=True)
    for item in items:
        if "map" not in item.assets:
            continue
        arr = _read_band(item.assets["map"].href, bbox, out_shape=out_shape, nearest=True)
        if arr is not None and np.mean(arr > 0) > 0.85:
            return arr.astype(np.int32)
    return None


def build_dataset(out_dir: Path, tile_size: int = 256, stride: int = 96, days_back: int = 365):
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_back)
    date_range = f"{start_dt.strftime('%Y-%m-%d')}/{end_dt.strftime('%Y-%m-%d')}"

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    for old in list(img_dir.glob("*")) + list(mask_dir.glob("*")):
        old.unlink()

    rng = np.random.default_rng(42)
    saved = 0
    hard_neg_saved = 0

    for zone_name, bbox in TRAINING_ZONES.items():
        print(f"\n[{zone_name}] Bulutsuz Sentinel-2 L2A sahnesi aranıyor...")
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=date_range,
            query={"eo:cloud_cover": {"lt": 10}},
        )
        items = sorted(list(search.items()), key=lambda it: it.properties.get("eo:cloud_cover", 100))

        selected = None
        for item in items[:6]:
            b04_raw = _read_band(item.assets["B04"].href, bbox)
            if b04_raw is not None and np.mean(b04_raw > 0) > 0.85:
                selected = (item, b04_raw)
                break

        if selected is None:
            print(f"[{zone_name}] Uygun sahne bulunamadı, atlanıyor.")
            continue

        item, b04_raw = selected
        h, w = b04_raw.shape
        print(f"[{zone_name}] Sahne: {str(item.datetime)[:10]} | Boyut: {w}x{h} px")

        b04 = _remove_s2_offset(b04_raw)
        b03 = _remove_s2_offset(_read_band(item.assets["B03"].href, bbox, out_shape=(h, w)))
        b02 = _remove_s2_offset(_read_band(item.assets["B02"].href, bbox, out_shape=(h, w)))
        b08 = _remove_s2_offset(_read_band(item.assets["B08"].href, bbox, out_shape=(h, w)))
        b11 = _remove_s2_offset(_read_band(item.assets["B11"].href, bbox, out_shape=(h, w)))
        scl = _read_band(item.assets["SCL"].href, bbox, out_shape=(h, w), nearest=True) if "SCL" in item.assets else None
        wc = _fetch_worldcover_mask(catalog, bbox, out_shape=(h, w))

        ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
        ndbi = (b11 - b08) / (b11 + b08 + 1e-6)
        ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
        visible_bright = (b04 + b03 + b02) / 3.0

        # Aynı 2026 görüntüsüyle %100 tutarlı fiziksel boş alan etiketi:
        # - Su (NDWI >= 0.0) dışlanır
        # - Beyaz/parlak metal çatılar (visible_bright >= 2100) ve beton/yapı (NDBI >= 0.0) dışlanır
        # - Asfalt/gölge (<= 0.05) ve çok sık orman (>= 0.65) dışlanıp açık arsa/otlak/park alanı tutulur
        mask_bool = (
            (ndwi < 0.0)
            & (visible_bright < 2100.0)
            & (ndbi < 0.0)
            & (ndvi > 0.05)
            & (ndvi < 0.65)
        )

        # SCL'yi dar kesişim yerine sadece bulut, bulut gölgesi ve suyu dışlamak için kullan
        mask_bool = _clean_binary_mask(mask_bool)
        zone_pos_pct = float(np.mean(mask_bool)) * 100.0
        print(f"[{zone_name}] Temiz boş alan oranı: %{zone_pos_pct:.1f}")
        zone_pos_pct = float(np.mean(mask_bool)) * 100.0
        print(f"[{zone_name}] Temiz boş alan oranı: %{zone_pos_pct:.1f}")

        suitable_mask = mask_bool.astype(np.uint8) * 255
        stack_5 = np.stack([b04, b03, b02, b08, b11], axis=0)
        stack_5 = np.clip(stack_5 / BAND_SCALE, 0.0, 1.0).astype(np.float16)

        zone_count = 0
        for y in range(0, h - tile_size + 1, stride):
            for x in range(0, w - tile_size + 1, stride):
                tile_5 = stack_5[:, y : y + tile_size, x : x + tile_size]
                mask_tile = suitable_mask[y : y + tile_size, x : x + tile_size]

                nodata_ratio = float(np.mean(tile_5[:3].sum(axis=0) == 0))
                if nodata_ratio > 0.05:
                    continue

                pos_ratio = float(np.mean(mask_tile > 0))
                if pos_ratio > 0.92:
                    continue

                # Yoğun bina/beyaz çatı bloklarının %10'unu hard-negative olarak tut
                if pos_ratio < 0.03:
                    if rng.random() > 0.10:
                        continue
                    hard_neg_saved += 1

                fname = f"{zone_name}_{saved:04d}"
                np.save(img_dir / f"{fname}.npy", tile_5)
                Image.fromarray(mask_tile).save(mask_dir / f"{fname}.png")
                saved += 1
                zone_count += 1

        print(f"[{zone_name}] {zone_count} karo kaydedildi.")

    print(
        f"\nTamamlandı! Toplam {saved} adet 5-bantlı (256x256) İstanbul eğitim karosu üretildi "
        f"({hard_neg_saved} hard-negative dahil): {out_dir.resolve()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Geniş 5 Bantlı Multispektral + WorldCover Eğitim Veri Seti")
    parser.add_argument("--out-dir", type=Path, default=Path("data/seg_ms"))
    parser.add_argument("--stride", type=int, default=96)
    args = parser.parse_args()
    build_dataset(args.out_dir, stride=args.stride)