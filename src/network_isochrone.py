import hashlib
import pickle
from pathlib import Path
import numpy as np
import geopandas as gpd
import networkx as nx
import osmnx as ox
from rasterio.io import MemoryFile
from shapely.geometry import LineString, MultiLineString, Point
from shapely import concave_hull
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point


def _tobler_effective_speed_kmh_vec(slopes_pct: np.ndarray) -> np.ndarray:
    """
    Tobler Yürüyüş Fonksiyonu (vektörel): v(s) = 6 * exp(-3.5 * |s + 0.05|) (km/sa).
    Gidiş-dönüş harmonik ortalama yürüyüş hızını (km/sa) döndürür.
    """
    s = np.clip(slopes_pct / 100.0, 0.0, 0.45)
    v_up = 6.0 * np.exp(-3.5 * np.abs(s + 0.05))
    v_down = 6.0 * np.exp(-3.5 * np.abs(-s + 0.05))
    return (2.0 * v_up * v_down) / np.maximum(v_up + v_down, 1e-6)


def _load_or_fetch_walk_graph(boundary_gdf: gpd.GeoDataFrame, buffer_m: float = 500.0):
    """
    Çalışma alanı + tampon bölgesi için OSM yaya yol ağını çeker,
    UTM projeksiyonuna çevirir ve hızlı binary pickle (.pkl) olarak önbelleğe alır.
    """
    b_utm = boundary_gdf.to_crs(boundary_gdf.estimate_utm_crs())
    buffered_wgs = gpd.GeoSeries(
        [b_utm.geometry.union_all().buffer(buffer_m)],
        crs=b_utm.crs,
    ).to_crs(epsg=4326).iloc[0]

    west, south, east, north = buffered_wgs.bounds
    cache_dir = Path("data/osm_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"walk_{west:.4f}_{south:.4f}_{east:.4f}_{north:.4f}".encode()).hexdigest()[:12]
    pkl_path = cache_dir / f"walk_{key}.pkl"
    graphml_path = cache_dir / f"walk_{key}.graphml"

    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            return pickle.load(f), key

    if graphml_path.exists():
        G_proj = ox.load_graphml(graphml_path)
        try:
            with open(pkl_path, "wb") as f:
                pickle.dump(G_proj, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass
        return G_proj, key

    ox.settings.requests_timeout = 30
    ox.settings.overpass_rate_limit = False

    G = ox.graph_from_polygon(buffered_wgs, network_type="walk", simplify=True)
    G_proj = ox.project_graph(G)
    try:
        with open(pkl_path, "wb") as f:
            pickle.dump(G_proj, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass
    return G_proj, key


def _attach_tobler_travel_times(
    G_proj,
    cache_key: str,
    slope_bytes: bytes | None = None,
):
    """
    Yol ağındaki tüm kenarlara vektörel NumPy örnekleme ile Copernicus DEM eğimine göre
    Tobler yürüyüş süresi (dakika) atar ve sonucu .pkl olarak önbelleğe alır.
    """
    cache_dir = Path("data/osm_cache")
    slope_sig = (
        hashlib.md5(slope_bytes[:8192] + str(len(slope_bytes)).encode()).hexdigest()[:10]
        if slope_bytes is not None
        else "noslope"
    )
    tobler_pkl = cache_dir / f"tobler_{cache_key}_{slope_sig}.pkl"

    if tobler_pkl.exists():
        with open(tobler_pkl, "rb") as f:
            return pickle.load(f)

    edges = list(G_proj.edges(keys=True, data=True))
    if not edges:
        return G_proj

    lengths = np.empty(len(edges), dtype=np.float64)
    mid_x = np.empty(len(edges), dtype=np.float64)
    mid_y = np.empty(len(edges), dtype=np.float64)
    nodes = G_proj.nodes

    for i, (u, v, k, data) in enumerate(edges):
        lengths[i] = float(data.get("length", 15.0))
        geom = data.get("geometry")
        if geom is not None:
            pt = geom.interpolate(0.5, normalized=True)
            mid_x[i] = pt.x
            mid_y[i] = pt.y
        else:
            mid_x[i] = (nodes[u]["x"] + nodes[v]["x"]) * 0.5
            mid_y[i] = (nodes[u]["y"] + nodes[v]["y"]) * 0.5

    slopes = np.zeros(len(edges), dtype=np.float32)

    if slope_bytes is not None:
        try:
            graph_crs = G_proj.graph.get("crs")
            with MemoryFile(slope_bytes) as sl_mem:
                with sl_mem.open() as sl_src:
                    arr = sl_src.read(1)
                    h, w = arr.shape
                    mid_gs = gpd.GeoSeries(
                        gpd.points_from_xy(mid_x, mid_y),
                        crs=graph_crs,
                    ).to_crs(sl_src.crs)
                    xs = mid_gs.x.to_numpy(dtype=np.float64)
                    ys = mid_gs.y.to_numpy(dtype=np.float64)

                    inv_t = ~sl_src.transform
                    cols = np.floor(inv_t.a * xs + inv_t.b * ys + inv_t.c).astype(np.int64)
                    rows = np.floor(inv_t.d * xs + inv_t.e * ys + inv_t.f).astype(np.int64)
                    valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)

                    sampled = np.zeros(len(edges), dtype=np.float32)
                    sampled[valid] = arr[rows[valid], cols[valid]]
                    slopes = np.where(np.isfinite(sampled) & (sampled >= 0), sampled, 0.0)
        except Exception:
            slopes = np.zeros(len(edges), dtype=np.float32)

    v_kmh = _tobler_effective_speed_kmh_vec(slopes)
    v_m_per_min = np.maximum((v_kmh * 1000.0) / 60.0, 5.0)
    travel_times = lengths / v_m_per_min

    for (u, v, k, data), sl_pct, t_min in zip(edges, slopes, travel_times):
        data["slope_pct"] = float(sl_pct)
        data["travel_time_min"] = float(t_min)

    try:
        with open(tobler_pkl, "wb") as f:
            pickle.dump(G_proj, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass

    return G_proj


def compute_top_k_isochrones(
    boundary_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
    walk_minutes: float = 10.0,
    slope_bytes: bytes | None = None,
) -> tuple[gpd.GeoDataFrame, dict]:
    """
    Önerilen Top-K noktalar için OSM yaya ağı + Tobler eğim düzeltmeli
    gerçek yürüme erişim poligonlarını (izokron) ve Öklid karşılaştırma
    metriklerini yüksek hızla hesaplar.
    """
    if points_gdf is None or points_gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"), {}

    G_proj, cache_key = _load_or_fetch_walk_graph(boundary_gdf)
    G_proj = _attach_tobler_travel_times(G_proj, cache_key, slope_bytes=slope_bytes)
    graph_crs = G_proj.graph.get("crs")
    nodes = G_proj.nodes

    node_ids = list(nodes())
    node_x = np.array([nodes[n]["x"] for n in node_ids], dtype=np.float64)
    node_y = np.array([nodes[n]["y"] for n in node_ids], dtype=np.float64)

    pts_proj = points_gdf.to_crs(graph_crs)

    flat_speed_kmh = float(_tobler_effective_speed_kmh_vec(np.array([0.0]))[0])
    flat_radius_m = (flat_speed_kmh * 1000.0 / 60.0) * walk_minutes
    euclidean_area_km2 = float((np.pi * (flat_radius_m ** 2)) / 1e6)

    records = []
    for _, row in pts_proj.iterrows():
        geom = row.geometry
        pt = geom.centroid if geom.geom_type != "Point" else geom
        nearest_idx = int(np.argmin(np.hypot(node_x - pt.x, node_y - pt.y)))
        center_node = node_ids[nearest_idx]

        # ego_graph kopyalamadan doğrudan Dijkstra ile erişilen düğümler
        reachable = nx.single_source_dijkstra_path_length(
            G_proj, center_node, cutoff=float(walk_minutes), weight="travel_time_min"
        )

        lines = []
        edge_slopes = []
        seen_edges = set()

        for u in reachable:
            ux, uy = nodes[u]["x"], nodes[u]["y"]
            for v, keydict in G_proj[u].items():
                if v not in reachable:
                    continue
                edge_pair = (u, v) if u <= v else (v, u)
                if edge_pair in seen_edges:
                    continue
                seen_edges.add(edge_pair)

                # İlk kenar verisini al
                data = next(iter(keydict.values()))
                e_geom = data.get("geometry")
                if e_geom is not None:
                    lines.append(e_geom)
                else:
                    lines.append(LineString([(ux, uy), (nodes[v]["x"], nodes[v]["y"])]))
                if "slope_pct" in data:
                    edge_slopes.append(float(data["slope_pct"]))

        if len(reachable) < 3:
            poly = pt.buffer(35.0, quad_segs=4)
        else:
            pts = MultiPoint([(nodes[u]["x"], nodes[u]["y"]) for u in reachable])
            poly = concave_hull(pts, ratio=0.25).buffer(25.0, quad_segs=4)

        net_area_km2 = float(poly.area / 1e6)
        eff_pct = float(min((net_area_km2 / max(euclidean_area_km2, 1e-6)) * 100.0, 100.0))
        mean_sl = float(np.mean(edge_slopes)) if edge_slopes else 0.0

        records.append({
            "point_rank": len(records) + 1,
            "walk_minutes": walk_minutes,
            "network_area_km2": round(net_area_km2, 3),
            "euclidean_area_km2": round(euclidean_area_km2, 3),
            "network_efficiency_pct": round(eff_pct, 1),
            "mean_street_slope_pct": round(mean_sl, 1),
            "geometry": poly,
        })

    iso_gdf = gpd.GeoDataFrame(records, crs=graph_crs).to_crs(epsg=4326)

    summary = {
        "walk_minutes": walk_minutes,
        "mean_efficiency_pct": float(np.mean([r["network_efficiency_pct"] for r in records])),
        "mean_network_area_km2": float(np.mean([r["network_area_km2"] for r in records])),
        "euclidean_area_km2": round(euclidean_area_km2, 3),
        "mean_street_slope_pct": float(np.mean([r["mean_street_slope_pct"] for r in records])),
        "tobler_enabled": slope_bytes is not None,
    }
    return iso_gdf, summary