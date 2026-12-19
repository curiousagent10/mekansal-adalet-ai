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


def priority_label(score_100: float) -> str:
    if score_100 >= 80:
        return "Acil İhtiyaç"
    if score_100 >= 60:
        return "Yüksek Öncelik"
    if score_100 >= 40:
        return "Orta Öncelik"
    return "Düşük Öncelik"


def walking_minutes(dist_m: float, speed_m_per_min: float = 80.0) -> int:
    return max(1, int(round(dist_m / speed_m_per_min)))


def describe_cell_reasons(row) -> str:
    """Bir ızgara hücresinin durumunu vatandaşın anlayacağı kısa cümlelerle özetler."""
    notes = []
    if row["ndvi_deficit_norm"] >= 0.65:
        notes.append("yeşil alan çok az")
    elif row["ndvi_deficit_norm"] >= 0.40:
        notes.append("yeşil alan sınırlı")

    if row["ndbi_norm"] >= 0.65:
        notes.append("bina yoğunluğu yüksek")
    if row["lst_norm_scaled"] >= 0.65:
        notes.append("yazın aşırı ısınıyor")
    if row["suit_norm"] >= 0.50:
        notes.append("uygun boş alan mevcut")

    if not notes:
        return "Bölge genel ortalamaya yakın"
    return ", ".join(notes).capitalize()


def compute_scores(grid_utm: gpd.GeoDataFrame, weights: dict) -> gpd.GeoDataFrame:
    """Hem Yanlı (Mod A) hem Adaletli (Mod B) skorları 0-1 ve 0-100 ölçeğinde hesaplar."""
    df = grid_utm.copy()

    df["ndvi_deficit_norm"] = 1.0 - minmax(df["ndvi"])
    df["ndbi_norm"] = minmax(df["ndbi"])
    df["lst_norm_scaled"] = minmax(df["lst_norm"])
    df["dist_norm"] = minmax(df["dist_to_facility_m"])
    df["prop_norm"] = minmax(df["property_value_index"])
    df["suit_norm"] = minmax(df["suitable_land_ratio"])

    # Mod A: Geçmiş yatırım yakınlığı + yüksek taşınmaz değeri (Yanlı / Rant Odaklı)
    df["score_biased"] = 0.60 * df["prop_norm"] + 0.40 * (1.0 - df["dist_norm"])

    # Mod B: Mekânsal Adalet (İhtiyaç Odaklı)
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
        weights["ndvi_deficit"] * df["ndvi_deficit_norm"]
        + weights["ndbi"] * df["ndbi_norm"]
        + weights["lst"] * df["lst_norm_scaled"]
        + weights["distance"] * df["dist_norm"]
        + weights["suitability"] * df["suit_norm"]
    ) / w_sum

    df["score_fair_100"] = np.round(df["score_fair"] * 100, 1)
    df["score_biased_100"] = np.round(df["score_biased"] * 100, 1)
    return df


def select_top_k_spaced(grid_utm: gpd.GeoDataFrame, score_col: str, k: int = 5, min_spacing_m: float = 500.0) -> gpd.GeoDataFrame:
    """En yüksek puanlı K aday hücreyi minimum mesafe kısıtıyla seçer."""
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


def evaluate_justice_impact(
    grid_utm: gpd.GeoDataFrame,
    existing_fac_utm: gpd.GeoDataFrame,
    new_sites_utm: gpd.GeoDataFrame,
    walk_threshold_m: float = 800.0,
) -> dict:
    """
    Yeni tesisler eklendiğinde erişilebilirlik Gini katsayısını,
    10 dk yürüme (800 m) kapsama oranını ve ortalama mesafeyi hesaplar.
    """
    centroids = grid_utm.geometry.centroid
    dist_before = centroids.distance(existing_fac_utm.geometry.union_all()).values

    combined_geom = gpd.GeoSeries(
        list(existing_fac_utm.geometry) + list(new_sites_utm.geometry.centroid),
        crs=grid_utm.crs,
    ).union_all()
    dist_after = centroids.distance(combined_geom).values

    # Erişilebilirlik skoru: A = 1 / (1 + d / 500) -> 0'a yaklaştıkça erişim zayıf, 1'e yaklaştıkça tam erişim
    access_before = 1.0 / (1.0 + dist_before / 500.0)
    access_after = 1.0 / (1.0 + dist_after / 500.0)

    cov_before = float(np.mean(dist_before <= walk_threshold_m) * 100.0)
    cov_after = float(np.mean(dist_after <= walk_threshold_m) * 100.0)

    return {
        "mean_dist_before_m": float(np.mean(dist_before)),
        "mean_dist_after_m": float(np.mean(dist_after)),
        "coverage_before_pct": cov_before,
        "coverage_after_pct": cov_after,
        "gini_before": gini_coefficient(access_before),
        "gini_after": gini_coefficient(access_after),
        "dist_before": dist_before,
        "dist_after": dist_after,
    }