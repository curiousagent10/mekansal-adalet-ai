import argparse
from pathlib import Path
import numpy as np
import requests
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.windows import Window, from_bounds, transform as win_transform
from shapely.geometry import box

from grid import extract_polygon_mask

WORLDPOP_URLS = [
    "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/TUR/tur_ppp_2020_constrained.tif",
    "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/TUR/tur_ppp_2020.tif",
]
LOCAL_CACHE_PATH = Path("data/worldpop_tur_2020.tif")

GDAL_ENV = {
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_USERAGENT": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
}


def _open_worldpop_source():
    """Önce yerel önbelleğe bakar; yoksa buluttan veya tek seferlik indirmeyle açar."""
    if LOCAL_CACHE_PATH.exists() and LOCAL_CACHE_PATH.stat().st_size > 1_000_000:
        return str(LOCAL_CACHE_PATH)

    # 1) Bulut üzerinden doğrudan (vsicurl) dene
    for url in WORLDPOP_URLS:
        try:
            with rasterio.Env(**GDAL_ENV):
                with rasterio.open(url) as src:
                    _ = src.crs
                    return url
        except Exception:
            continue

    # 2) vsicurl engellendiyse constrained (~35 MB) dosyayı bir kez data/ klasörüne indir
    LOCAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    for url in WORLDPOP_URLS:
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                stream=True,
                timeout=60,
            )
            if resp.status_code == 200:
                tmp_path = LOCAL_CACHE_PATH.with_suffix(".tmp")
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                tmp_path.replace(LOCAL_CACHE_PATH)
                return str(LOCAL_CACHE_PATH)
        except Exception:
            continue

    raise RuntimeError("WorldPop sunucusundan dosya indirilemedi.")


def fetch_worldpop_layer(
    boundary_gdf: gpd.GeoDataFrame,
    out_path: Path | None = None,
) -> tuple[bytes | None, dict[str, str]]:
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    boundary_wgs = boundary_gdf.to_crs(epsg=4326)
    union_geom = extract_polygon_mask(boundary_wgs)
    west, south, east, north = union_geom.bounds

    pad = 0.002
    source_path = _open_worldpop_source()

    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(source_path) as src:
            win = from_bounds(west - pad, south - pad, east + pad, north + pad, transform=src.transform)
            win = win.round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, src.width, src.height))
            if win.width < 1 or win.height < 1:
                return None, {}

            arr = src.read(1, window=win).astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                arr = np.where(arr == nodata, 0.0, arr)
            arr = np.where((arr < 0) | np.isnan(arr), 0.0, arr).astype(np.float32)

            profile = src.profile.copy()
            profile.update(
                height=arr.shape[0],
                width=arr.shape[1],
                transform=win_transform(win, src.transform),
                driver="GTiff",
                count=1,
                dtype="float32",
                nodata=0.0,
                compress="lzw",
            )

    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(arr, 1)
        raw_bytes = mem.read()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw_bytes)

    meta = {
        "source": "WorldPop 2020 (100m)",
        "bbox_pop": f"{int(round(float(arr.sum()))):,}".replace(",", "."),
    }
    return raw_bytes, meta


def attach_population_to_grid(
    grid_utm: gpd.GeoDataFrame,
    pop_raster_bytes: bytes | None = None,
) -> tuple[gpd.GeoDataFrame, str]:
    """
    Her ızgara hücresine tahmini kişi sayısını ('pop_count') ve 0-1 arası
    normalize yoğunluk skorunu ('pop_norm') ekler.
    """
    gdf = grid_utm.copy()

    if pop_raster_bytes is not None:
        with MemoryFile(pop_raster_bytes) as mem:
            with mem.open() as src:
                arr = src.read(1).astype(np.float32)
                arr = np.where((arr < 0) | np.isnan(arr), 0.0, arr)
                grid_ras = gdf.to_crs(src.crs)

                shapes = ((geom, idx + 1) for idx, geom in enumerate(grid_ras.geometry))
                id_grid = rasterize(
                    shapes=shapes,
                    out_shape=arr.shape,
                    transform=src.transform,
                    fill=0,
                    dtype="int32",
                )

                sums = np.bincount(id_grid.ravel(), weights=arr.ravel(), minlength=len(gdf) + 1)[1:]
                counts = np.bincount(id_grid.ravel(), minlength=len(gdf) + 1)[1:]

                zero_idx = np.where(counts == 0)[0]
                if len(zero_idx) > 0:
                    centroids = grid_ras.iloc[zero_idx].geometry.centroid
                    for i, pt in zip(zero_idx, centroids):
                        r, c = src.index(pt.x, pt.y)
                        if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
                            sums[i] = float(arr[r, c])

        gdf["pop_count"] = np.maximum(sums, 0.0).astype(np.float32)
        status = "Gerçek WorldPop (100m)"
    else:
        ndbi = gdf["ndbi"].to_numpy(dtype=np.float32) if "ndbi" in gdf.columns else np.full(len(gdf), 0.3)
        ndbi_pos = np.clip((ndbi + 0.3) / 1.0, 0.05, 1.0)
        area_ha = (gdf.geometry.area.to_numpy(dtype=np.float32) / 10000.0).clip(min=0.25)
        gdf["pop_count"] = (ndbi_pos * area_ha * 180.0).astype(np.float32)
        status = "Simülasyon"

    p98 = float(np.percentile(gdf["pop_count"], 98)) if len(gdf) > 0 else 1.0
    gdf["pop_norm"] = np.clip(gdf["pop_count"] / (p98 + 1e-6), 0.0, 1.0).astype(np.float32)
    return gdf, status


def apply_population_weight(
    scored_utm: gpd.GeoDataFrame,
    base_weights: dict[str, float],
    pop_weight: float,
) -> gpd.GeoDataFrame:
    """Mevcut adalet skoruna Nüfus Yoğunluğu ağırlığını matematiksel olarak harmanlar."""
    if pop_weight <= 0 or "pop_norm" not in scored_utm.columns:
        return scored_utm

    gdf = scored_utm.copy()
    base_sum = sum(base_weights.values())
    total_w = base_sum + pop_weight
    if total_w <= 0:
        return gdf

    base_score = gdf["score_fair"].to_numpy(dtype=np.float32)
    pop_norm = gdf["pop_norm"].to_numpy(dtype=np.float32)

    blended = (base_score * base_sum + pop_norm * pop_weight) / total_w
    gdf["score_fair"] = blended
    gdf["score_fair_100"] = np.clip(blended * 100.0, 0.0, 100.0)
    return gdf


def compute_population_impact(
    scored_utm: gpd.GeoDataFrame,
    impact_fair: dict | None,
    impact_biased: dict | None,
    walk_threshold_m: float = 800.0,
) -> dict | None:
    """10 dakikalık (~800 m) yürüme mesafesine giren gerçek kişi sayısını hesaplar."""
    if impact_fair is None or "pop_count" not in scored_utm.columns:
        return None

    pop = scored_utm["pop_count"].to_numpy(dtype=np.float64)
    total_pop = float(pop.sum())
    if total_pop <= 0:
        return None

    before = float(pop[impact_fair["dist_before"] <= walk_threshold_m].sum())
    after_fair = float(pop[impact_fair["dist_after"] <= walk_threshold_m].sum())
    after_biased = float(pop[impact_biased["dist_after"] <= walk_threshold_m].sum())

    return {
        "total_pop": int(round(total_pop)),
        "pop_before": int(round(before)),
        "pop_after_fair": int(round(after_fair)),
        "pop_after_biased": int(round(after_biased)),
        "gained_fair": int(round(after_fair - before)),
        "gained_biased": int(round(after_biased - before)),
        "pct_before": (before / total_pop) * 100.0,
        "pct_after_fair": (after_fair / total_pop) * 100.0,
        "pct_after_biased": (after_biased / total_pop) * 100.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WorldPop 100m Türkiye Nüfus Verisi Testi")
    parser.add_argument("--out", type=Path, default=Path("outputs/satellite/worldpop.tif"))
    args = parser.parse_args()

    print("WorldPop 100m Türkiye katmanından İTÜ çevresi çekiliyor...")
    test_gdf = gpd.GeoDataFrame(geometry=[box(29.010, 41.095, 29.040, 41.118)], crs="EPSG:4326")
    _, info = fetch_worldpop_layer(test_gdf, out_path=args.out)
    print("Tamamlandı:", info)
    print(f"Kaydedildi: {args.out.resolve()}")