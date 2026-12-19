import numpy as np
import geopandas as gpd


def minmax(series: np.ndarray) -> np.ndarray:
    s = np.asarray(series, dtype="float64")
    mn, mx = np.nanmin(s), np.nanmax(s)
    if mx - mn < 1e-9:
        return np.zeros_like(s)
    return (s - mn) / (mx - mn)


def gini_coefficient(values: np.ndarray) -> float:
    """0 = tam eşitlik, 1 = maksimum eşitsizlik."""
    x = np.sort(np.maximum(np.asarray(values, dtype="float64"), 0.0))
    n = len(x)
    if n == 0 or np.sum(x) == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * x)) / (n * np.sum(x)) - (n + 1) / n)


def compute_scores(grid_utm: gpd.GeoDataFrame, weights: dict) -> gpd.GeoDataFrame:
    """Hem Yanlı (Mod A) hem Adaletli (Mod B) skorları hesaplar."""
    df = grid_utm.copy()

    ndvi_deficit = 1.0 - minmax(df["ndvi"])
    ndbi_norm = minmax(df["ndbi"])
    lst_norm = minmax(df["lst_norm"])
    dist_norm = minmax(df["dist_to_facility_m"])
    prop_norm = minmax(df["property_value_index"])
    suit_norm = minmax(df["suitable_land_ratio"])

    # Mod A: Geçmiş yatırım yakınlığı + yüksek taşınmaz değeri (Yanlı belediye modeli)
    df["score_biased"] = 0.60 * prop_norm + 0.40 * (1.0 - dist_norm)

    # Mod B: Mekânsal Adalet modeli (kullanıcı ağırlıklarıyla şeffaf skorlama)
    w_sum = (
        weights["ndvi_deficit"]
        + weights["ndbi"]
        + weights["lst"]
        + weights["distance"]
        + weights["suitability"]
    )
    if w_sum <= 0:
        w_sum = 1.0

    df["score_fair"] = (
        weights["ndvi_deficit"] * ndvi_deficit
        + weights["ndbi"] * ndbi_norm
        + weights["lst"] * lst_norm
        + weights["distance"] * dist_norm
        + weights["suitability"] * suit_norm
    ) / w_sum

    return df


def select_top_k_spaced(grid_utm: gpd.GeoDataFrame, score_col: str, k: int = 5, min_spacing_m: float = 500.0) -> gpd.GeoDataFrame:
    """
    En yüksek puanlı K aday hücreyi, birbirinin dibine yığılmayacak şekilde
    minimum mesafe kısıtıyla (non-maximum suppression) seçer.
    """
    ordered = grid_utm.sort_values(score_col, ascending=False).copy()
    selected_idx = []
    selected_pts = []

    for idx, row in ordered.iterrows():
        pt = row.geometry.centroid
        if all(pt.distance(prev) >= min_spacing_m for prev in selected_pts):
            selected_idx.append(idx)
            selected_pts.append(pt)
        if len(selected_idx) == k:
            break

    return grid_utm.loc[selected_idx].copy()


def evaluate_justice_impact(grid_utm: gpd.GeoDataFrame, existing_fac_utm: gpd.GeoDataFrame, new_sites_utm: gpd.GeoDataFrame) -> dict:
    """Yeni tesisler eklendiğinde ortalama erişim mesafesi ve Gini eşitsizliği değişimini hesaplar."""
    centroids = grid_utm.geometry.centroid
    dist_before = centroids.distance(existing_fac_utm.geometry.union_all()).values

    combined_geom = gpd.GeoSeries(
        list(existing_fac_utm.geometry) + list(new_sites_utm.geometry.centroid),
        crs=grid_utm.crs,
    ).union_all()
    dist_after = centroids.distance(combined_geom).values

    return {
        "mean_dist_before_m": float(np.mean(dist_before)),
        "mean_dist_after_m": float(np.mean(dist_after)),
        "max_dist_before_m": float(np.max(dist_before)),
        "max_dist_after_m": float(np.max(dist_after)),
        "gini_before": gini_coefficient(dist_before),
        "gini_after": gini_coefficient(dist_after),
        "dist_before": dist_before,
        "dist_after": dist_after,
    }