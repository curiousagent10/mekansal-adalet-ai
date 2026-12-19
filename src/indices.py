import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import Point


def compute_normalized_index(band_a: np.ndarray, band_b: np.ndarray) -> np.ndarray:
    """(A - B) / (A + B) — NDVI (NIR, Red) veya NDBI (SWIR, NIR) için."""
    a = band_a.astype("float32")
    b = band_b.astype("float32")
    denom = a + b
    return np.where(denom == 0, np.nan, (a - b) / denom)


def sample_raster_to_grid(grid_utm: gpd.GeoDataFrame, raster_path: str, col_name: str) -> gpd.GeoDataFrame:
    """Tek bantlı bir GeoTIFF türevini (NDVI, NDBI, LST veya AI maskesi) grid hücrelerine ortalar."""
    grid = grid_utm.copy()
    values = []
    with rasterio.open(raster_path) as src:
        grid_r = grid.to_crs(src.crs)
        for geom in grid_r.geometry:
            try:
                out_img, _ = mask(src, [geom], crop=True, nodata=np.nan)
                valid = out_img[0][~np.isnan(out_img[0])]
                values.append(float(np.mean(valid)) if valid.size > 0 else np.nan)
            except ValueError:
                values.append(np.nan)

    grid[col_name] = values
    grid[col_name] = grid[col_name].fillna(grid[col_name].median())
    return grid


def generate_demo_area_and_features(center_lat: float = 41.1055, center_lon: float = 29.0250, radius_deg: float = 0.025):
    """
    Gerçek veri yüklenmeden önce sistemi uçtan uca test etmek için
    örnek sınır ve mevcut tesisler (kasıtlı olarak bir bölgede kümelenmiş) üretir.
    """
    from shapely.geometry import box

    boundary = gpd.GeoDataFrame(
        {"name": ["Test Çalışma Alanı"]},
        geometry=[box(center_lon - radius_deg, center_lat - radius_deg * 0.75,
                      center_lon + radius_deg, center_lat + radius_deg * 0.75)],
        crs="EPSG:4326",
    )

    # Kasıtlı eşitsizlik: Mevcut park/tesisler alanın güneybatısında kümelenmiş
    rng = np.random.default_rng(42)
    fac_lons = rng.uniform(center_lon - radius_deg * 0.85, center_lon - radius_deg * 0.05, size=6)
    fac_lats = rng.uniform(center_lat - radius_deg * 0.60, center_lat + radius_deg * 0.10, size=6)
    facilities = gpd.GeoDataFrame(
        {"facility_id": range(1, 7), "type": ["Mevcut Tesis"] * 6},
        geometry=[Point(lon, lat) for lon, lat in zip(fac_lons, fac_lats)],
        crs="EPSG:4326",
    )
    return boundary, facilities


def attach_synthetic_satellite_features(grid_utm: gpd.GeoDataFrame, facilities_utm: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Gerçek uydu rasterı yoksa; kuzeydoğuda yoğun yapılaşma (yüksek NDBI, düşük NDVI),
    güneybatıda ise yüksek emlak değeri ve bol yeşil alan simüle eder.
    """
    grid = grid_utm.copy()
    centroids = grid.geometry.centroid
    xs = centroids.x.values
    ys = centroids.y.values

    nx = (xs - xs.min()) / (xs.max() - xs.min() + 1e-9)
    ny = (ys - ys.min()) / (ys.max() - ys.min() + 1e-9)
    rng = np.random.default_rng(7)

    # Kuzeydoğu (nx+ny yüksek): betonlaşmış, sıcak, az yeşil, emlak değeri görece düşük
    urban_gradient = 0.55 * nx + 0.45 * ny
    grid["ndvi"] = np.clip(0.65 - 0.55 * urban_gradient + rng.normal(0, 0.06, len(grid)), -0.1, 0.9)
    grid["ndbi"] = np.clip(-0.15 + 0.65 * urban_gradient + rng.normal(0, 0.05, len(grid)), -0.4, 0.7)
    grid["lst_norm"] = np.clip(0.25 + 0.65 * urban_gradient + rng.normal(0, 0.05, len(grid)), 0.0, 1.0)
    grid["property_value_index"] = np.clip(0.90 - 0.65 * urban_gradient + rng.normal(0, 0.07, len(grid)), 0.05, 1.0)
    grid["suitable_land_ratio"] = np.clip(0.35 + rng.uniform(0, 0.55, len(grid)), 0.05, 1.0)

    # Mevcut tesislere en yakın Öklid mesafesi (metre)
    fac_union = facilities_utm.geometry.union_all()
    grid["dist_to_facility_m"] = centroids.distance(fac_union)
    return grid