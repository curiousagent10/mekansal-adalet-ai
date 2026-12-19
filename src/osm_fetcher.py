from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import requests
import geopandas as gpd
from shapely.geometry import Point

from grid import extract_polygon_mask

# Yalnızca tüm dünyayı (Türkiye dahil) kapsayan küresel Overpass sunucuları
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

FACILITY_FILTERS = {
    "Park / Yeşil Alan": [
        '["leisure"="park"]',
        '["leisure"="garden"]',
        '["leisure"="recreation_ground"]',
        '["landuse"="recreation_ground"]',
    ],
    "Okul / Eğitim": [
        '["amenity"="school"]',
        '["amenity"="kindergarten"]',
        '["amenity"="college"]',
        '["amenity"="university"]',
        '["building"="school"]',
        '["landuse"="education"]',
    ],
    "Sağlık / Hastane": [
        '["amenity"="hospital"]',
        '["amenity"="clinic"]',
        '["amenity"="doctors"]',
        '["healthcare"="centre"]',
        '["healthcare"="clinic"]',
    ],
    "Spor Alanı": [
        '["leisure"="sports_centre"]',
        '["leisure"="pitch"]',
        '["leisure"="stadium"]',
        '["leisure"="fitness_centre"]',
    ],
    "Çocuk Oyun Alanı": [
        '["leisure"="playground"]',
    ],
    "Kütüphane / Kültür": [
        '["amenity"="library"]',
        '["amenity"="community_centre"]',
        '["amenity"="arts_centre"]',
    ],
}


def _query_mirror(url: str, query: str, headers: dict, timeout_s: int):
    resp = requests.post(url, data={"data": query}, headers=headers, timeout=(6, timeout_s))
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    payload = resp.json()
    if "elements" not in payload:
        raise RuntimeError("Geçersiz JSON yanıtı")
    return payload


def fetch_osm_facilities(
    boundary_gdf: gpd.GeoDataFrame,
    facility_type: str = "Park / Yeşil Alan",
    timeout_s: int = 20,
) -> gpd.GeoDataFrame:
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    boundary_wgs = boundary_gdf.to_crs(epsg=4326)
    union_geom = extract_polygon_mask(boundary_wgs)
    west, south, east, north = union_geom.bounds

    tags = FACILITY_FILTERS.get(facility_type, FACILITY_FILTERS["Park / Yeşil Alan"])
    bbox_str = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"

    # 1) Yerel disk önbelleği
    cache_dir = Path("data/osm_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.md5(f"{bbox_str}_{facility_type}".encode("utf-8")).hexdigest()[:12]
    cache_file = cache_dir / f"{cache_key}.geojson"
    if cache_file.exists():
        try:
            cached_gdf = gpd.read_file(cache_file)
            if len(cached_gdf) > 0:
                return cached_gdf.set_crs(epsg=4326) if cached_gdf.crs is None else cached_gdf.to_crs(epsg=4326)
        except Exception:
            pass

    query_lines = [f"[out:json][timeout:{timeout_s}];", "("]
    for tag in tags:
        query_lines.append(f"  nwr{tag}({bbox_str});")
    query_lines.append(");")
    query_lines.append("out center;")
    query = "\n".join(query_lines)

    headers = {
        "User-Agent": "MekansalAdaletAI/1.0 (ITU Geomatics Academic Project)",
        "Accept": "application/json",
    }

    # 2) Küresel sunuculara paralel sor, ilk döneni anında al
    data = None
    errors = []
    pool = ThreadPoolExecutor(max_workers=len(OVERPASS_URLS))
    try:
        future_map = {
            pool.submit(_query_mirror, url, query, headers, timeout_s): url
            for url in OVERPASS_URLS
        }
        for fut in as_completed(future_map):
            url = future_map[fut]
            try:
                data = fut.result()
                break
            except Exception as exc:
                short_host = url.split("//")[1].split("/")[0]
                errors.append(f"{short_host}: {exc}")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if data is None:
        raise RuntimeError(" | ".join(errors[:3]))

    rows = []
    seen_coords = set()
    clip_geom = union_geom.buffer(0.0005)

    for el in data.get("elements", []):
        if "lat" in el and "lon" in el:
            lat, lon = el["lat"], el["lon"]
        elif "center" in el:
            lat, lon = el["center"]["lat"], el["center"]["lon"]
        else:
            continue

        key = (round(lat, 4), round(lon, 4))
        if key in seen_coords:
            continue

        pt = Point(lon, lat)
        if not clip_geom.contains(pt):
            continue

        seen_coords.add(key)
        el_tags = el.get("tags", {})
        name = el_tags.get("name") or el_tags.get("official_name") or facility_type
        rows.append({"name": name, "type": facility_type, "geometry": pt})

    if not rows:
        return gpd.GeoDataFrame({"name": [], "type": [], "geometry": []}, crs="EPSG:4326")

    result_gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    result_gdf.to_file(cache_file, driver="GeoJSON")
    return result_gdf

def fetch_protected_green_areas(boundary_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Çalışma alanı içindeki mevcut park, orman, koru, mezarlık, spor sahası ve su
    alanlarını OSM'den çeker ve yerel önbellekte saklar.
    """
    import hashlib
    from pathlib import Path
    import requests
    from shapely.geometry import Polygon

    b_wgs = boundary_gdf.to_crs(epsg=4326)
    west, south, east, north = b_wgs.total_bounds

    cache_dir = Path("data/osm_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"protected_{west:.4f}_{south:.4f}_{east:.4f}_{north:.4f}".encode()).hexdigest()[:12]
    cache_file = cache_dir / f"protected_{key}.geojson"

    if cache_file.exists():
        try:
            cached = gpd.read_file(cache_file)
            if not cached.empty:
                return cached
        except Exception:
            pass

    query = f"""
    [out:json][timeout:25];
    (
      way["leisure"~"^(park|nature_reserve|pitch|stadium|playground)$"]({south},{west},{north},{east});
      relation["leisure"~"^(park|nature_reserve|pitch|stadium|playground)$"]({south},{west},{north},{east});
      way["landuse"~"^(forest|cemetery|recreation_ground|military)$"]({south},{west},{north},{east});
      relation["landuse"~"^(forest|cemetery|recreation_ground|military)$"]({south},{west},{north},{east});
      way["natural"~"^(wood|water|wetland)$"]({south},{west},{north},{east});
      relation["natural"~"^(wood|water|wetland)$"]({south},{west},{north},{east});
    );
    out geom;
    """

    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]
    data = None
    for url in endpoints:
        try:
            resp = requests.post(url, data={"data": query}, timeout=25)
            if resp.status_code == 200:
                data = resp.json()
                break
        except Exception:
            continue

    if not data:
        return gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")

    polys = []
    for el in data.get("elements", []):
        if el.get("type") == "way" and "geometry" in el:
            coords = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(coords) >= 4 and coords[0] == coords[-1]:
                poly = Polygon(coords)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if not poly.is_empty:
                    polys.append(poly)
        elif el.get("type") == "relation" and "members" in el:
            for mem in el["members"]:
                if mem.get("role", "outer") in ("outer", "") and "geometry" in mem:
                    coords = [(p["lon"], p["lat"]) for p in mem["geometry"]]
                    if len(coords) >= 4 and coords[0] == coords[-1]:
                        poly = Polygon(coords)
                        if not poly.is_valid:
                            poly = poly.buffer(0)
                        if not poly.is_empty:
                            polys.append(poly)

    if not polys:
        return gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")

    gdf = gpd.GeoDataFrame({"geometry": polys}, crs="EPSG:4326")
    gdf = gpd.clip(gdf, b_wgs)
    if not gdf.empty:
        try:
            gdf.to_file(cache_file, driver="GeoJSON")
        except Exception:
            pass
    return gdf