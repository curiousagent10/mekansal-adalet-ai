import time
import requests
import geopandas as gpd
from shapely.geometry import Point
from grid import extract_polygon_mask

OVERPASS_URLS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
]

HEADERS = {
    "User-Agent": "MekansalAdaletAI/1.0 (ITU Geomatics Academic Project)",
    "Accept": "application/json",
}

FACILITY_FILTERS = {
    "Park / Yeşil Alan": '["leisure"~"park|garden|playground"]',
    "Hastane / Sağlık": '["amenity"~"hospital|clinic"]',
    "Okul / Eğitim": '["amenity"="school"]',
}


def fetch_osm_facilities(boundary_gdf: gpd.GeoDataFrame, facility_type: str = "Park / Yeşil Alan") -> gpd.GeoDataFrame:
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    boundary_wgs = boundary_gdf.to_crs(epsg=4326)
    union_geom = boundary_wgs.geometry.union_all()
    west, south, east, north = union_geom.bounds

    if not (-180 <= west <= 180 and -180 <= east <= 180 and -90 <= south <= 90 and -90 <= north <= 90):
        raise ValueError(f"Sınır koordinatları WGS84 aralığında değil: {(west, south, east, north)}")

    tag_filter = FACILITY_FILTERS.get(facility_type, FACILITY_FILTERS["Park / Yeşil Alan"])
    query = f"[out:json][timeout:10];nwr{tag_filter}({south:.6f},{west:.6f},{north:.6f},{east:.6f});out center;"

    data = None
    last_err = None
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code} ({url})"
                time.sleep(1.0)
                continue
            text = resp.text.strip()
            if not text.startswith("{"):
                last_err = f"JSON dönmedi ({url}): {text[:100]}"
                time.sleep(1.0)
                continue
            data = resp.json()
            break
        except Exception as exc:
            last_err = f"{url} -> {exc}"
            time.sleep(1.0)

    if data is None:
        raise RuntimeError(f"OpenStreetMap sunucularına ulaşılamadı ({last_err})")

    rows = []
    for el in data.get("elements", []):
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        if lat is None or lon is None:
            continue
        tags = el.get("tags", {})
        name = tags.get("name", facility_type)
        rows.append({"name": name, "type": facility_type, "geometry": Point(lon, lat)})

    if not rows:
        return gpd.GeoDataFrame({"name": [], "type": [], "geometry": []}, crs="EPSG:4326")

    fac_gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    fac_gdf = gpd.clip(fac_gdf, union_geom).reset_index(drop=True)
    return fac_gdf