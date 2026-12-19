import numpy as np
import geopandas as gpd
from shapely.geometry import box


def create_analysis_grid(boundary_gdf: gpd.GeoDataFrame, cell_size_m: int = 250) -> gpd.GeoDataFrame:
    """
    Verilen herhangi bir sınır GeoJSON'ını otomatik olarak yerel UTM CRS'ye dönüştürür
    ve belirtilen metrik boyutta analiz ızgarası (grid) üretir.
    """
    if boundary_gdf.crs is None:
        boundary_gdf = boundary_gdf.set_crs(epsg=4326)

    utm_crs = boundary_gdf.estimate_utm_crs()
    boundary_utm = boundary_gdf.to_crs(utm_crs)
    union_geom = boundary_utm.geometry.union_all()

    minx, miny, maxx, maxy = union_geom.bounds
    xs = np.arange(minx, maxx, cell_size_m)
    ys = np.arange(miny, maxy, cell_size_m)

    cells = [box(x, y, x + cell_size_m, y + cell_size_m) for x in xs for y in ys]
    grid = gpd.GeoDataFrame({"geometry": cells}, crs=utm_crs)

    # Sadece sınır içi kesişen hücreleri tut ve sınırla kırp
    grid = gpd.clip(grid, union_geom).reset_index(drop=True)
    grid["cell_id"] = grid.index
    grid["area_m2"] = grid.geometry.area
    # Çok küçük kenar artıklarını temizle (%15 eşiği)
    grid = grid[grid["area_m2"] >= (cell_size_m ** 2) * 0.15].reset_index(drop=True)
    grid["cell_id"] = grid.index
    return grid