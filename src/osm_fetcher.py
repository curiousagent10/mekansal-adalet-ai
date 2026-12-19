import requests
import geopandas as gpd
from shapely.geometry import Point

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

FACILITY_FILTERS = {
    "Park / Yeşil Alan": '["leisure"~"park|garden|playground"]',
    "Hastane / Sağlık": '["amenity"~"hospital|clinic"]',
    "Okul / Eğitim": '["amenity"="school"]',
}


def fetch_osm_facilities(boundary_gdf: gpd.GeoDataFrame, facility_type: str = "Park / Yeşil Alan") -> gpd.GeoDataFrame:
    """
    Verilen sınır GeoDataFrame'i içindeki mevcut sosyal donatıları
    OpenStreetMap Overpass API üzerinden çeker ve sınıra göre kırpar.
    """
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    boundary_wgs = boundary_gdf.to_crs(epsg=4326)
    union_geom = boundary_wgs.geometry.union_all()
    west, south, east, north = union_geom.bounds

    tag_filter = FACILITY_FILTERS.get(facility_type, FACILITY_FILTERS["Park / Yeşil Alan"])
    query = f"""
    [out:json][timeout:25];
    (
      node{tag_filter}({south},{west},{north},{east});
      way{tag_filter}({south},{west},{north},{east});
      relation{tag_filter}({south},{west},{north},{east});
    );
    out center;
    """

    data = None
    last_err = None
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(url, data={"data": query}, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as exc:
            last_err = exc

    if data is None:
        raise RuntimeError(f"OpenStreetMap sunucusuna ulaşılamadı: {last_err}")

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