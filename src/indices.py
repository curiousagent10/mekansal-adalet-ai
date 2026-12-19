import numpy as np
import geopandas as gpd
from rasterio.io import MemoryFile
from rasterio.mask import mask
from shapely.geometry import Point, box


def compute_normalized_index(band_a: np.ndarray, band_b: np.ndarray) -> np.ndarray:
    """(A - B) / (A + B) — NDVI (NIR, Red) veya NDBI (SWIR, NIR) için."""
    a = band_a.astype("float32")
    b = band_b.astype("float32")
    denom = a + b
    return np.where(denom == 0, np.nan, (a - b) / denom)


def sample_raster_bytes_to_grid(grid_utm: gpd.GeoDataFrame, file_bytes: bytes, col_name: str) -> gpd.GeoDataFrame:
    """
    Yüklenen tek bantlı GeoTIFF dosyasını (NDVI, NDBI, LST veya PyTorch AI maskesi)
    veri tipinden bağımsız olarak (uint8/float32) ızgara hücrelerine ortalar.
    """
    grid = grid_utm.copy()
    values = []

    with MemoryFile(file_bytes) as memfile:
        with memfile.open() as src:
            grid_r = grid.to_crs(src.crs)
            nodata = src.nodata
            for geom in grid_r.geometry:
                try:
                    out_img, _ = mask(src, [geom], crop=True, filled=False)
                    valid = out_img[0].compressed().astype("float32")
                    if nodata is not None:
                        valid = valid[valid != nodata]
                    valid = valid[~np.isnan(valid)]
                    values.append(float(np.mean(valid)) if valid.size > 0 else np.nan)
                except ValueError:
                    values.append(np.nan)

    grid[col_name] = values
    median_val = grid[col_name].median()
    grid[col_name] = grid[col_name].fillna(0.0 if np.isnan(median_val) else median_val)
    return grid


def generate_demo_area_and_features(center_lat: float = 41.1055, center_lon: float = 29.0250, radius_deg: float = 0.025):
    """Gerçek veri yüklenmeden önce sistemi test etmek için örnek sınır ve tesisler üretir."""
    boundary = gpd.GeoDataFrame(
        {"name": ["Test Çalışma Alanı"]},
        geometry=[
            box(
                center_lon - radius_deg,
                center_lat - radius_deg * 0.75,
                center_lon + radius_deg,
                center_lat + radius_deg * 0.75,
            )
        ],
        crs="EPSG:4326",
    )

    rng = np.random.default_rng(42)
    fac_lons = rng.uniform(center_lon - radius_deg * 0.85, center_lon - radius_deg * 0.05, size=6)
    fac_lats = rng.uniform(center_lat - radius_deg * 0.60, center_lat + radius_deg * 0.10, size=6)
    facilities = gpd.GeoDataFrame(
        {"name": [f"Mevcut Tesis {i}" for i in range(1, 7)], "type": ["Park / Yeşil Alan"] * 6},
        geometry=[Point(lon, lat) for lon, lat in zip(fac_lons, fac_lats)],
        crs="EPSG:4326",
    )
    return boundary, facilities


def attach_features_hybrid(
    grid_utm: gpd.GeoDataFrame,
    facilities_utm: gpd.GeoDataFrame,
    raster_bytes_map: dict | None = None,
) -> tuple[gpd.GeoDataFrame, dict]:
    """
    Yüklenen GeoTIFF katmanlarını gerçek rasterdan okur; yüklenmeyen katmanlar için
    tutarlı sentetik yedek üretir ve hangi katmanın gerçek olduğunu raporlar.
    """
    raster_bytes_map = raster_bytes_map or {}
    grid = grid_utm.copy()
    centroids = grid.geometry.centroid
    xs = centroids.x.values
    ys = centroids.y.values

    nx = (xs - xs.min()) / (xs.max() - xs.min() + 1e-9)
    ny = (ys - ys.min()) / (ys.max() - ys.min() + 1e-9)
    rng = np.random.default_rng(7)
    urban_gradient = 0.55 * nx + 0.45 * ny

    # Varsayılan sentetik katmanlar
    grid["ndvi"] = np.clip(0.65 - 0.55 * urban_gradient + rng.normal(0, 0.06, len(grid)), -0.1, 0.9)
    grid["ndbi"] = np.clip(-0.15 + 0.65 * urban_gradient + rng.normal(0, 0.05, len(grid)), -0.4, 0.7)
    grid["lst_norm"] = np.clip(0.25 + 0.65 * urban_gradient + rng.normal(0, 0.05, len(grid)), 0.0, 1.0)
    grid["property_value_index"] = np.clip(0.90 - 0.65 * urban_gradient + rng.normal(0, 0.07, len(grid)), 0.05, 1.0)
    grid["suitable_land_ratio"] = np.clip(0.35 + rng.uniform(0, 0.55, len(grid)), 0.05, 1.0)

    source_status = {
        "ndvi": "Simülasyon",
        "ndbi": "Simülasyon",
        "lst_norm": "Simülasyon",
        "suitable_land_ratio": "Simülasyon",
    }

    # Gerçek GeoTIFF yüklenen katmanların üzerine yaz
    for col_name, file_bytes in raster_bytes_map.items():
        if file_bytes is not None:
            grid = sample_raster_bytes_to_grid(grid, file_bytes, col_name)
            source_status[col_name] = "Gerçek GeoTIFF"

    # Mevcut tesislere en yakın mesafe (metre)
    if len(facilities_utm) > 0:
        fac_union = facilities_utm.geometry.union_all()
        grid["dist_to_facility_m"] = centroids.distance(fac_union)
    else:
        grid["dist_to_facility_m"] = 2000.0

    return grid, source_status