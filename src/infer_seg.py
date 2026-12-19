from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.io import MemoryFile
from rasterio.mask import mask as rasterio_mask
from shapely.geometry import Point
import torch
import segmentation_models_pytorch as smp

from train_seg import MultispectralParcelNet

_MODEL_CACHE: dict[tuple[str, int], tuple[torch.nn.Module, torch.device]] = {}


def _load_model(model_path: str | Path, in_channels: int):
    key = (str(Path(model_path).resolve()), in_channels)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if in_channels == 5:
        model = MultispectralParcelNet(in_channels=5).to(device)
    else:
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=in_channels,
            classes=1,
        ).to(device)

    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    _MODEL_CACHE[key] = (model, device)
    return model, device


def predict_geotiff_bytes(
    tif_bytes: bytes,
    model_path: str | Path,
    tile_size: int = 256,
    stride: int = 192,
) -> bytes:
    """
    3 bantlı RGB veya 5 bantlı (B04,B03,B02,B08,B11) GeoTIFF baytlarından
    boş/uygun alan olasılık haritası (float32 GeoTIFF baytları) üretir.
    """
    with MemoryFile(tif_bytes) as mem:
        with mem.open() as src:
            in_channels = 5 if src.count >= 5 else 3
            arr = src.read(list(range(1, in_channels + 1))).astype(np.float32)  # (C, H, W)
            profile = src.profile.copy()

    # Ölçek kontrolü: 5 bant için [0,1] (/4000), 3 bant için [0,1] (/255)
    if in_channels == 5:
        if float(arr.max()) > 1.5:
            arr = np.clip(arr / 4000.0, 0.0, 1.0)
    else:
        if float(arr.max()) > 1.5:
            arr = np.clip(arr / 255.0, 0.0, 1.0)

    c, h, w = arr.shape
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h > 0 or pad_w > 0:
        arr_pad = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    else:
        arr_pad = arr

    _, hp, wp = arr_pad.shape
    model, device = _load_model(model_path, in_channels)

    prob_sum = np.zeros((hp, wp), dtype=np.float32)
    weight_sum = np.zeros((hp, wp), dtype=np.float32)

    ys = list(range(0, max(1, hp - tile_size + 1), stride))
    if ys[-1] != hp - tile_size:
        ys.append(hp - tile_size)
    xs = list(range(0, max(1, wp - tile_size + 1), stride))
    if xs[-1] != wp - tile_size:
        xs.append(wp - tile_size)

    with torch.no_grad():
        for y in ys:
            for x in xs:
                patch = arr_pad[:, y : y + tile_size, x : x + tile_size]
                tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(tensor)
                prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
                prob_sum[y : y + tile_size, x : x + tile_size] += prob
                weight_sum[y : y + tile_size, x : x + tile_size] += 1.0

    prob_map = (prob_sum / np.maximum(weight_sum, 1e-6))[:h, :w].astype(np.float32)

    profile.update(count=1, dtype="float32", nodata=None)
    with MemoryFile() as out_mem:
        with out_mem.open(**profile) as dst:
            dst.write(prob_map, 1)
        return out_mem.read()


def snap_cells_to_best_open_pixel(
    sites_utm: gpd.GeoDataFrame,
    ai_mask_bytes: bytes | None,
) -> list[Point]:
    """
    Her önerilen ızgara karesi içinde AI boş alan olasılığının en yüksek olduğu
    pikseli bulup WGS84 (EPSG:4326) nokta listesi döndürür.
    """
    if ai_mask_bytes is None or len(sites_utm) == 0:
        return list(sites_utm.geometry.centroid.to_crs(epsg=4326))

    pts_src_crs = []
    with MemoryFile(ai_mask_bytes) as mem:
        with mem.open() as src:
            sites_ras = sites_utm.to_crs(src.crs)
            for geom in sites_ras.geometry:
                try:
                    out_img, out_tr = rasterio_mask(
                        src, [geom], crop=True, filled=True, nodata=-1.0
                    )
                    arr = out_img[0]
                    if arr.size > 0 and float(arr.max()) > 0.05:
                        r, c = np.unravel_index(int(np.argmax(arr)), arr.shape)
                        x, y = rasterio.transform.xy(out_tr, r, c)
                        pts_src_crs.append(Point(x, y))
                    else:
                        pts_src_crs.append(geom.centroid)
                except Exception:
                    pts_src_crs.append(geom.centroid)
            src_crs = src.crs

    return list(gpd.GeoSeries(pts_src_crs, crs=src_crs).to_crs(epsg=4326))

def apply_exclusion_mask(
    ai_mask_bytes: bytes,
    exclusion_gdf: gpd.GeoDataFrame | None,
) -> bytes:
    """
    Mevcut park, orman, mezarlık, spor sahası ve su poligonlarını AI olasılık
    haritasında kesin olarak 0.0 (yasak alan) yapar.
    """
    if exclusion_gdf is None or exclusion_gdf.empty:
        return ai_mask_bytes

    from rasterio.features import rasterize

    with MemoryFile(ai_mask_bytes) as mem:
        with mem.open() as src:
            arr = src.read(1).astype(np.float32)
            profile = src.profile.copy()
            excl_proj = exclusion_gdf.to_crs(src.crs)
            shapes = [
                (geom, 1)
                for geom in excl_proj.geometry
                if geom is not None and not geom.is_empty
            ]
            if not shapes:
                return ai_mask_bytes

            mask_arr = rasterize(
                shapes=shapes,
                out_shape=(src.height, src.width),
                transform=src.transform,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            )
            arr[mask_arr == 1] = 0.0

    with MemoryFile() as out_mem:
        with out_mem.open(**profile) as dst:
            dst.write(arr, 1)
        return out_mem.read()
def apply_slope_mask(
    ai_mask_bytes: bytes,
    slope_bytes: bytes | None,
    max_slope_pct: float = 15.0,
) -> tuple[bytes, float]:
    """
    Eğimi max_slope_pct (%) değerinin üzerindeki dik yamaçları AI olasılık
    haritasında kesin olarak 0.0 yapar. Dışlanan alan yüzdesini de döndürür.
    """
    if slope_bytes is None:
        return ai_mask_bytes, 0.0

    from rasterio.warp import reproject, Resampling

    with MemoryFile(ai_mask_bytes) as ai_mem:
        with ai_mem.open() as ai_src:
            arr = ai_src.read(1).astype(np.float32)
            profile = ai_src.profile.copy()
            slope_aligned = np.zeros((ai_src.height, ai_src.width), dtype=np.float32)

            with MemoryFile(slope_bytes) as sl_mem:
                with sl_mem.open() as sl_src:
                    reproject(
                        source=rasterio.band(sl_src, 1),
                        destination=slope_aligned,
                        src_transform=sl_src.transform,
                        src_crs=sl_src.crs,
                        dst_transform=ai_src.transform,
                        dst_crs=ai_src.crs,
                        resampling=Resampling.bilinear,
                    )

            steep_mask = slope_aligned > float(max_slope_pct)
            steep_ratio_pct = float(np.mean(steep_mask) * 100.0)
            arr[steep_mask] = 0.0

    with MemoryFile() as out_mem:
        with out_mem.open(**profile) as dst:
            dst.write(arr, 1)
        return out_mem.read(), steep_ratio_pct