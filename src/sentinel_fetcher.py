import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds, transform as win_transform
from shapely.geometry import box
import pystac_client
import planetary_computer

from grid import extract_polygon_mask

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

GDAL_ENV = {
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
}


def _remove_s2_offset(arr: np.ndarray) -> np.ndarray:
    valid = arr[arr > 0]
    if valid.size > 0 and float(np.percentile(valid, 5)) > 900.0:
        return np.clip(arr - 1000.0, 0.0, None)
    return arr

def _read_clipped_band(href: str, bbox_wgs84: tuple, out_shape: tuple | None = None):
    """Cloud Optimized GeoTIFF (COG) dosyasından yalnızca bbox içindeki pencereyi okur."""
    west, south, east, north = bbox_wgs84
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as src:
            b_native = transform_bounds("EPSG:4326", src.crs, west, south, east, north, densify_pts=21)
            win = from_bounds(*b_native, transform=src.transform)
            win = win.round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, src.width, src.height))
            if win.width < 2 or win.height < 2:
                return None, None

            if out_shape is not None:
                arr = src.read(1, window=win, out_shape=out_shape, resampling=Resampling.bilinear).astype(np.float32)
            else:
                arr = src.read(1, window=win).astype(np.float32)

            profile = src.profile.copy()
            profile.update(
                height=arr.shape[0],
                width=arr.shape[1],
                transform=win_transform(win, src.transform),
                driver="GTiff",
                count=1,
                dtype="float32",
                compress="lzw",
            )
            return arr, profile


def _write_geotiff_bytes(arr: np.ndarray, profile: dict, out_path: Path | None = None) -> bytes:
    """Diziyi GeoTIFF baytlarına çevirir; out_path verilirse diske de kaydeder."""
    prof = profile.copy()
    if arr.ndim == 2:
        prof.update(count=1, dtype=str(arr.dtype), height=arr.shape[0], width=arr.shape[1])
    else:
        prof.update(count=arr.shape[0], dtype=str(arr.dtype), height=arr.shape[1], width=arr.shape[2])

    with MemoryFile() as mem:
        with mem.open(**prof) as dst:
            if arr.ndim == 2:
                dst.write(arr, 1)
            else:
                dst.write(arr)
        raw_bytes = mem.read()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw_bytes)

    return raw_bytes


def _stretch_uint8(band: np.ndarray) -> np.ndarray:
    valid = band[band > 0]
    if valid.size == 0:
        return np.zeros_like(band, dtype=np.uint8)
    lo, hi = np.percentile(valid, (2, 98))
    return np.clip((band - lo) / (hi - lo + 1e-6) * 255.0, 0, 255).astype(np.uint8)


def fetch_satellite_layers(
    boundary_gdf: gpd.GeoDataFrame,
    out_dir: Path | None = None,
    days_back: int = 365,
    max_cloud: int = 20,
) -> tuple[dict[str, bytes | None], dict[str, str]]:
    """
    Verilen sınır GeoDataFrame'i için:
      - Sentinel-2 L2A -> gerçek NDVI, NDBI, RGB (.tif)
      - Landsat-8/9 C2 L2 -> gerçek normalize LST (.tif)
    katmanlarını çeker.
    """
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    boundary_wgs = boundary_gdf.to_crs(epsg=4326)
    union_geom = extract_polygon_mask(boundary_wgs)
    bbox = union_geom.bounds  # (west, south, east, north)

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_back)
    date_range = f"{start_dt.strftime('%Y-%m-%d')}/{end_dt.strftime('%Y-%m-%d')}"

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    rasters: dict[str, bytes | None] = {"ndvi": None, "ndbi": None, "lst_norm": None, "rgb": None}
    meta: dict[str, str] = {}

    # 1) Sentinel-2 L2A (NDVI, NDBI, RGB)
    s2_search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    s2_items = sorted(list(s2_search.items()), key=lambda it: it.properties.get("eo:cloud_cover", 100))

    for item in s2_items[:5]:
        b04, prof = _read_clipped_band(item.assets["B04"].href, bbox)
        if b04 is None or np.mean(b04 > 0) < 0.6:
            continue

        h, w = b04.shape
        b03, _ = _read_clipped_band(item.assets["B03"].href, bbox, out_shape=(h, w))
        b02, _ = _read_clipped_band(item.assets["B02"].href, bbox, out_shape=(h, w))
        b08, _ = _read_clipped_band(item.assets["B08"].href, bbox, out_shape=(h, w))
        b11, _ = _read_clipped_band(item.assets["B11"].href, bbox, out_shape=(h, w))

        ndvi = np.clip((b08 - b04) / (b08 + b04 + 1e-6), -1.0, 1.0).astype(np.float32)
        ndbi = np.clip((b11 - b08) / (b11 + b08 + 1e-6), -1.0, 1.0).astype(np.float32)
        rgb = np.stack([_stretch_uint8(b04), _stretch_uint8(b03), _stretch_uint8(b02)], axis=0)
        ms5 = np.stack([
            _remove_s2_offset(b04),
            _remove_s2_offset(b03),
            _remove_s2_offset(b02),
            _remove_s2_offset(b08),
            _remove_s2_offset(b11),
        ], axis=0)
        ms5 = np.clip(ms5 / 4000.0, 0.0, 1.0).astype(np.float32)

        rasters["ndvi"] = _write_geotiff_bytes(ndvi, prof, out_dir / "ndvi.tif" if out_dir else None)
        rasters["ndbi"] = _write_geotiff_bytes(ndbi, prof, out_dir / "ndbi.tif" if out_dir else None)
        rasters["rgb"] = _write_geotiff_bytes(rgb, prof, out_dir / "rgb.tif" if out_dir else None)
        rasters["ms5"] = _write_geotiff_bytes(ms5, prof, out_dir / "ms5.tif" if out_dir else None)

        s2_date = str(item.datetime)[:10]
        s2_cloud = item.properties.get("eo:cloud_cover", 0)
        meta["sentinel2"] = f"{s2_date} (Bulut: %{s2_cloud:.1f})"
        break

    # 2) Landsat-8/9 C2 L2 (Yüzey Sıcaklığı / LST)
    ls_search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    ls_items = sorted(list(ls_search.items()), key=lambda it: it.properties.get("eo:cloud_cover", 100))

    for item in ls_items[:5]:
        if "lwir11" not in item.assets:
            continue
        lwir, prof = _read_clipped_band(item.assets["lwir11"].href, bbox)
        if lwir is None or np.mean(lwir > 0) < 0.6:
            continue

        # Landsat C2 L2 termal ölçekleme -> Santigrat -> 0-1 normalize ısı adası skoru
        valid_mask = lwir > 0
        celsius = np.where(valid_mask, lwir * 0.00341802 + 149.0 - 273.15, np.nan)
        lo, hi = np.nanpercentile(celsius, (2, 98))
        lst_norm = np.clip((celsius - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        lst_norm = np.nan_to_num(lst_norm, nan=0.5).astype(np.float32)

        rasters["lst_norm"] = _write_geotiff_bytes(lst_norm, prof, out_dir / "lst.tif" if out_dir else None)

        ls_date = str(item.datetime)[:10]
        meta["landsat"] = f"{ls_date} ({lo:.1f}°C – {hi:.1f}°C)"
        break

    return rasters, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Planetary Computer'dan Gerçek Sentinel-2 & Landsat Verisi Çek")
    parser.add_argument("--geojson", type=Path, default=None, help="Çalışma alanı sınırı (.geojson)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/satellite"))
    args = parser.parse_args()

    if args.geojson and args.geojson.exists():
        b_gdf = gpd.read_file(args.geojson)
    else:
        print("[Bilgi] GeoJSON verilmedi, İTÜ Ayazağa çevresi test sınırı kullanılıyor.")
        b_gdf = gpd.GeoDataFrame(geometry=[box(29.010, 41.095, 29.040, 41.118)], crs="EPSG:4326")

    print("Planetary Computer STAC API'den bulutsuz uydu görüntüleri aranıyor...")
    _, info = fetch_satellite_layers(b_gdf, out_dir=args.out_dir)
    print("Tamamlandı:", info)
    print(f"Üretilen GeoTIFF dosyaları: {args.out_dir.resolve()}")