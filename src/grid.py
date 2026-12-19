import numpy as np
import geopandas as gpd
from shapely.geometry import box, Polygon, MultiPolygon, GeometryCollection
from shapely.ops import unary_union


def extract_polygon_mask(gdf: gpd.GeoDataFrame):
    """
    GeoDataFrame içindeki Polygon/MultiPolygon geometrilerini (GeometryCollection
    içindekiler dahil) ayıklayıp geçerli bir (Multi)Polygon döndürür.
    Dosya yalnızca çizgi/nokta içeriyorsa dış bükey örtü (convex_hull) üretir.
    """
    polys = []

    def _collect(geom):
        if geom is None or geom.is_empty:
            return
        if isinstance(geom, (Polygon, MultiPolygon)):
            polys.append(geom)
        elif isinstance(geom, GeometryCollection):
            for sub in geom.geoms:
                _collect(sub)

    for g in gdf.geometry:
        _collect(g)

    if polys:
        merged = unary_union(polys)
        if not merged.is_valid:
            merged = merged.buffer(0)
        return merged

    hull = gdf.geometry.union_all().convex_hull
    if isinstance(hull, (Polygon, MultiPolygon)):
        return hull
    raise ValueError("Yüklenen GeoJSON dosyası geçerli bir alan (Polygon) oluşturamıyor.")


def create_analysis_grid(boundary_gdf: gpd.GeoDataFrame, cell_size_m: int = 250) -> gpd.GeoDataFrame:
    """
    Verilen herhangi bir sınır GeoJSON'ını otomatik olarak yerel UTM CRS'ye dönüştürür
    ve belirtilen metrik boyutta analiz ızgarası (grid) üretir.
    """
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    utm_crs = boundary_gdf.estimate_utm_crs()
    boundary_utm = boundary_gdf.to_crs(utm_crs)
    union_geom = extract_polygon_mask(boundary_utm)

    minx, miny, maxx, maxy = union_geom.bounds
    xs = np.arange(minx, maxx, cell_size_m)
    ys = np.arange(miny, maxy, cell_size_m)

    cells = [box(x, y, x + cell_size_m, y + cell_size_m) for x in xs for y in ys]
    grid = gpd.GeoDataFrame({"geometry": cells}, crs=utm_crs)

    mask_series = gpd.GeoSeries([union_geom], crs=utm_crs)
    grid = gpd.clip(grid, mask_series).reset_index(drop=True)
    grid["cell_id"] = grid.index
    grid["area_m2"] = grid.geometry.area
    grid = grid[grid["area_m2"] >= (cell_size_m ** 2) * 0.15].reset_index(drop=True)
    grid["cell_id"] = grid.index
    return grid