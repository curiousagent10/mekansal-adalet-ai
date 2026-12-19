import hashlib
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.io import MemoryFile
from rasterio.merge import merge
from rasterio.warp import calculate_default_transform, reproject, Resampling
import pystac_client
import planetary_computer

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def fetch_copernicus_slope(boundary_gdf: gpd.GeoDataFrame) -> tuple[bytes | None, dict | None]:
    """
    Microsoft Planetary Computer'dan Copernicus DEM (30m) verisini çeker,
    UTM (metre) koordinat sisteminde % eğim (slope) rasterı üretir ve yerel önbellekte saklar.
    """
    b_wgs = boundary_gdf.to_crs(epsg=4326)
    west, south, east, north = b_wgs.total_bounds

    # Kenar türev (gradient) hatasını önlemek için ~500m tampon
    pad = 0.005
    bbox_pad = [west - pad, south - pad, east + pad, north + pad]

    cache_dir = Path("data/dem_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"slope30_{west:.4f}_{south:.4f}_{east:.4f}_{north:.4f}".encode()).hexdigest()[:12]
    cache_file = cache_dir / f"slope_{key}.tif"

    if cache_file.exists():
        tif_bytes = cache_file.read_bytes()
        with MemoryFile(tif_bytes) as mem:
            with mem.open() as src:
                arr = src.read(1)
                valid = arr[np.isfinite(arr) & (arr >= 0)]
                meta = {
                    "mean_slope_pct": float(np.mean(valid)) if valid.size else 0.0,
                    "max_slope_pct": float(np.max(valid)) if valid.size else 0.0,
                }
        return tif_bytes, meta

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(collections=["cop-dem-glo-30"], bbox=bbox_pad)
    items = list(search.items())
    if not items:
        return None, None

    hrefs = [it.assets["data"].href for it in items if "data" in it.assets]
    if not hrefs:
        return None, None

    gdal_env = {
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    }

    with rasterio.Env(**gdal_env):
        srcs = [rasterio.open(h) for h in hrefs]
        try:
            mosaic, src_transform = merge(srcs, bounds=bbox_pad)
            src_crs = srcs[0].crs
            dem_4326 = mosaic[0].astype(np.float32)
        finally:
            for s in srcs:
                s.close()

    # Doğru metre bazlı eğim hesabı için çalışma alanının UTM projeksiyonuna (30m) aktar
    utm_crs = b_wgs.estimate_utm_crs()
    src_h, src_w = dem_4326.shape
    src_bounds = rasterio.transform.array_bounds(src_h, src_w, src_transform)

    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, utm_crs, src_w, src_h, *src_bounds, resolution=30.0
    )
    dem_utm = np.full((dst_h, dst_w), np.nan, dtype=np.float32)

    reproject(
        source=dem_4326,
        destination=dem_utm,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=utm_crs,
        resampling=Resampling.bilinear,
        dst_nodata=np.nan,
    )

    # Geçersiz/deniz piksellerini temizle ve % eğim hesapla: hypot(dz/dx, dz/dy) * 100
    valid_mask = np.isfinite(dem_utm) & (dem_utm > -500.0)
    dem_clean = np.where(valid_mask, dem_utm, 0.0)
    dz_dy, dz_dx = np.gradient(dem_clean, 30.0, 30.0)
    slope_pct = (np.hypot(dz_dx, dz_dy) * 100.0).astype(np.float32)
    slope_pct = np.where(valid_mask, slope_pct, 0.0).astype(np.float32)

    profile = {
        "driver": "GTiff",
        "height": dst_h,
        "width": dst_w,
        "count": 1,
        "dtype": "float32",
        "crs": utm_crs,
        "transform": dst_transform,
        "compress": "deflate",
    }

    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(slope_pct, 1)
        tif_bytes = mem.read()

    try:
        cache_file.write_bytes(tif_bytes)
    except Exception:
        pass

    valid_vals = slope_pct[valid_mask]
    meta = {
        "mean_slope_pct": float(np.mean(valid_vals)) if valid_vals.size else 0.0,
        "max_slope_pct": float(np.max(valid_vals)) if valid_vals.size else 0.0,
    }
    return tif_bytes, meta