"""Local feature engine.

All feature layers (GEE rasters + OSM vectors) are stored in data/layers and turned
into one aligned multi-band GeoTIFF (feature_stack.tif). Features for ANY location
are then computed locally by sampling the stack - no external API at run time.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features as rfeatures
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


# --------------------------------------------------------------------------- helpers
def _disk(radius_px: int) -> np.ndarray:
    r = max(int(radius_px), 1)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype("float32")


def focal_mean(arr: np.ndarray, radius_px: int) -> np.ndarray:
    """NaN-aware circular moving mean (the 'mean around each point')."""
    k = _disk(radius_px)
    valid = np.isfinite(arr).astype("float32")
    filled = np.where(valid > 0, arr, 0).astype("float32")
    s = ndimage.convolve(filled, k, mode="nearest")
    n = ndimage.convolve(valid, k, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / n
    out[n == 0] = np.nan
    return out


def distance_raster(gdf: gpd.GeoDataFrame, shape, transform, res: float) -> np.ndarray:
    """Euclidean distance (m) from every cell to the nearest feature of gdf."""
    if gdf is None or gdf.empty:
        return np.full(shape, 50_000.0, dtype="float32")
    mask = rfeatures.rasterize(((g, 1) for g in gdf.geometry if g is not None and not g.is_empty),
                               out_shape=shape, transform=transform, fill=0, all_touched=True,
                               dtype="uint8")
    if mask.any():
        dist = (ndimage.distance_transform_edt(mask == 0) * res).astype("float32")
    else:
        dist = np.full(shape, np.inf, dtype="float32")
    # features outside the grid: only cells that are closer to the grid edge than to any feature inside can change
    h, w = shape
    x0, y1 = transform.c, transform.f
    x1, y0 = x0 + w * res, y1 - h * res
    outer = gdf.geometry[~gdf.geometry.within(box(x0, y0, x1, y1))].difference(box(x0, y0, x1, y1))
    outer = outer[~outer.is_empty]
    if len(outer):
        r, c = np.indices(shape)
        edge = (np.minimum(np.minimum(r, h - 1 - r), np.minimum(c, w - 1 - c)) + 0.5) * res
        rr, cc = np.nonzero(dist > edge)
        if len(rr):
            pts = shapely.get_coordinates(shapely.segmentize(outer.values, res))
            d, _ = cKDTree(pts).query(np.c_[x0 + (cc + 0.5) * res, y1 - (rr + 0.5) * res])
            dist[rr, cc] = np.minimum(dist[rr, cc], d)
    return dist


def grid_xy(shape, transform):
    rows, cols = np.indices(shape)
    xs, ys = rasterio.transform.xy(transform, rows.ravel(), cols.ravel(), offset="center")
    return np.asarray(xs).reshape(shape), np.asarray(ys).reshape(shape)


def osm_box(layer: str) -> tuple:
    """lon/lat box in which an OSM layer is downloaded (study area + margin)."""
    m, b = C.OSM_MARGIN_DEG[layer], C.BBOX
    return tuple(round(v, 4) for v in (b[0] - m, b[1] - m, b[2] + m, b[3] + m))


def margin_shortfall(layer: str, dist: np.ndarray, transform, cells=None) -> float:
    """Share of cells (all, or the mask `cells`) whose distance is longer than the way to the edge of the download box, i.e. cells for which
    a nearer facility could exist beyond the downloaded data (should be 0)."""
    b = osm_box(layer)
    x, y = to_projected([b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]])
    gx, gy = grid_xy(dist.shape, transform)
    to_edge = np.minimum(np.minimum(gx - max(x[0], x[2]), min(x[1], x[3]) - gx),
                         np.minimum(gy - max(y[0], y[1]), min(y[2], y[3]) - gy))
    short = dist > to_edge
    return float((short if cells is None else short[cells]).mean())


def load_osm(layer: str) -> gpd.GeoDataFrame:
    try:
        g = gpd.read_file(C.OSM_GPKG, layer=layer)
    except Exception:
        return gpd.GeoDataFrame(geometry=[], crs=C.CRS_PROJECTED)
    # user-uploaded extra features for this layer (DSS "upload feature data")
    extra = C.UPLOADS / f"extra_{layer}.gpkg"
    if extra.exists():
        g = pd.concat([g.to_crs(C.CRS_PROJECTED), gpd.read_file(extra).to_crs(C.CRS_PROJECTED)])
    return gpd.GeoDataFrame(g, crs=C.CRS_PROJECTED).to_crs(C.CRS_PROJECTED)


# --------------------------------------------------------------------------- valued area
@lru_cache(maxsize=1)
def district():
    """District polygon in the projected CRS, or None when the boundary file is missing (= no clipping)."""
    if not C.DISTRICT.exists():
        return None
    return gpd.read_file(C.DISTRICT).to_crs(C.CRS_PROJECTED).union_all()


def valued_mask(landcover, profile) -> np.ndarray:
    """True for the grid cells that get a value: inside the district and not water."""
    ok = np.asarray(landcover) != C.WATER_CLASS
    if district() is not None:
        ok &= rfeatures.rasterize([(district(), 1)], out_shape=ok.shape, transform=profile["transform"],
                                  fill=0, dtype="uint8") == 1
    return ok


def listing_distance(profile, xy) -> np.ndarray:
    """Distance (m) from every grid cell to the nearest listing (n x 2 array of projected coordinates)."""
    gx, gy = grid_xy((profile["height"], profile["width"]), profile["transform"])
    return cKDTree(np.asarray(xy)).query(np.c_[gx.ravel(), gy.ravel()])[0].reshape(gx.shape)


def is_valued(feats: pd.DataFrame) -> bool:
    """The same rule for one sampled location (first row of sample_stack)."""
    r = feats.iloc[0]
    if feats[C.STACK_BANDS].isna().all(axis=1).iloc[0] or r["landcover"] == C.WATER_CLASS:
        return False
    return district() is None or bool(district().covers(gpd.points_from_xy([r["x"]], [r["y"]])[0]))


# --------------------------------------------------------------------------- stack
def build_stack(out: Path = C.STACK_TIF) -> Path:
    """Build feature_stack.tif from gee_features.tif + osm_layers.gpkg."""
    with rasterio.open(C.GEE_TIF) as src:
        gee = src.read().astype("float32")
        profile = src.profile
        transform, shape, res = src.transform, (src.height, src.width), src.res[0]
        if src.nodata is not None:
            gee[gee == src.nodata] = np.nan
    assert str(profile["crs"]).upper().endswith(C.CRS_PROJECTED.split(":")[1]), \
        f"gee_features.tif must be in {C.CRS_PROJECTED}, found {profile['crs']}"
    bands = dict(zip(C.GEE_BANDS, gee))
    r_px = int(round(C.FOCAL_RADIUS_M / res))
    layers = {}
    for b in C.FOCAL_BANDS:
        name = "builtup_share" if b == "built" else b
        layers[name] = focal_mean(bands[b], r_px)
    layers["landcover"] = bands["landcover"]
    # distance to city centre
    cx, cy = gpd.GeoSeries(gpd.points_from_xy([C.CITY_CENTRE[0]], [C.CITY_CENTRE[1]]),
                           crs=4326).to_crs(C.CRS_PROJECTED).iloc[0].coords[0]
    gx, gy = grid_xy(shape, transform)
    layers["dist_center"] = np.hypot(gx - cx, gy - cy).astype("float32")
    for k in C.OSM_LAYERS:
        d = layers[f"dist_{k}"] = distance_raster(load_osm(k), shape, transform, res)
        if margin_shortfall(k, d, transform, valued_mask(layers["landcover"], {"transform": transform})) > 0:
            print(f"! dist_{k}: increase OSM_MARGIN_DEG['{k}'] in config.py and run step 1 again")
    write_stack(layers, profile, out)
    return out


def _scale(band: str) -> float:
    return float(C.STACK_SCALE.get(band, 1))


def _decode(raw, band: str):
    """Int32 stack values -> float32 physical values (nodata -> NaN)."""
    raw = np.asarray(raw, dtype="float64")
    return np.where(raw == C.STACK_NODATA, np.nan, raw / _scale(band)).astype("float32")


def write_stack(layers: dict, profile, out: Path = C.STACK_TIF):
    profile = profile.copy()
    profile.update(count=len(C.STACK_BANDS), dtype="int32", nodata=C.STACK_NODATA,
                   compress="deflate", predictor=2, tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(out, "w", **profile) as dst:
        for i, b in enumerate(C.STACK_BANDS, 1):
            v = np.asarray(layers[b], dtype="float64")
            q = np.where(np.isfinite(v), np.round(v * _scale(b)), C.STACK_NODATA).astype("int32")
            dst.write(q, i)
            dst.set_band_description(i, b)
        dst.scales = tuple(1 / _scale(b) for b in C.STACK_BANDS)   # GIS software shows physical values


def read_stack(path: Path = C.STACK_TIF, res: float | None = None):
    """Read the stack; with res (m) coarser than the native grid it is aggregated band by band
    (mean for continuous bands, mode for the categorical land-cover band)."""
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        f = 1 if not res else max(1, int(round(res / src.res[0])))
        if f == 1:
            layers = {b: _decode(src.read(i), b) for i, b in enumerate(C.STACK_BANDS, 1)}
            return layers, src.profile
        h, w = src.height // f, src.width // f
        layers = {b: _decode(src.read(i, out_shape=(h, w), window=rasterio.windows.Window(0, 0, w * f, h * f),
                                      out_dtype="float64",
                                      resampling=Resampling.mode if b == "landcover" else Resampling.average), b)
                  for i, b in enumerate(C.STACK_BANDS, 1)}
        profile = src.profile.copy()
        profile.update(width=w, height=h, transform=src.transform * rasterio.Affine.scale(f))
        return layers, profile


def update_distance_band(layer: str, path: Path = C.STACK_TIF):
    """Recompute one distance band after new feature data was uploaded."""
    layers, profile = read_stack(path)
    shape = (profile["height"], profile["width"])
    layers[f"dist_{layer}"] = distance_raster(load_osm(layer), shape, profile["transform"],
                                              profile["transform"].a)
    write_stack(layers, profile, path)


# --------------------------------------------------------------------------- sampling
def to_projected(lon, lat):
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(C.CRS_PROJECTED)
    return pts.x.values, pts.y.values


def sample_stack(lon, lat, path: Path = C.STACK_TIF) -> pd.DataFrame:
    """Spatial features for arbitrary lon/lat points (vectorised)."""
    x, y = to_projected(np.atleast_1d(lon), np.atleast_1d(lat))
    with rasterio.open(path) as src:
        raw = np.array(list(src.sample(zip(x, y))), dtype="float64").reshape(len(x), len(C.STACK_BANDS))
        vals = np.column_stack([_decode(raw[:, i], b) for i, b in enumerate(C.STACK_BANDS)])
        inside = [(0 <= r < src.height and 0 <= c < src.width)
                  for r, c in (src.index(xx, yy) for xx, yy in zip(x, y))]
    df = pd.DataFrame(vals, columns=C.STACK_BANDS)
    df.loc[~np.array(inside), :] = np.nan
    df.insert(0, "y", y)
    df.insert(0, "x", x)
    return df


def stack_bounds_wgs84(path: Path = C.STACK_TIF):
    with rasterio.open(path) as src:
        b = gpd.GeoSeries.from_xy([src.bounds.left, src.bounds.right],
                                  [src.bounds.bottom, src.bounds.top], crs=src.crs).to_crs(4326)
    return [[b.y.min(), b.x.min()], [b.y.max(), b.x.max()]]


def _osm_date():
    m = C.LAYERS / "osm_metadata.json"
    return json.loads(m.read_text())["download_date"] if m.exists() else "download date"


S2P = f"{C.S2_PERIOD[0]} → {C.S2_PERIOD[1]} median"
FEATURE_DOCS = {  # name: (unit, source / processing, date, resolution) -> data_dictionary.md + report
    "ndvi": ("index (-1..1)", "Sentinel-2 SR Harmonized cloud-masked composite (B8,B4); focal mean", S2P, "10 m → 30 m grid"),
    "ndbi": ("index (-1..1)", "Sentinel-2 SR (B11,B8); focal mean", S2P, "20 m → 30 m grid"),
    "mndwi": ("index (-1..1)", "Sentinel-2 SR (B3,B11); focal mean", S2P, "20 m → 30 m grid"),
    "viirs": ("nW/cm²/sr", "NOAA VIIRS DNB monthly VCMSLCFG, median; focal mean", C.VIIRS_PERIOD, "~463 m"),
    "elevation": ("m", "SRTM GL1 v3 (USGS/SRTMGL1_003); focal mean", "2000 (Feb)", "30 m"),
    "slope": ("degrees", "ee.Terrain.slope(SRTM); focal mean", "2000 (Feb)", "30 m"),
    "builtup_share": ("fraction 0..1", "ESA WorldCover v200 class 50 share within radius", "2021", "10 m → 30 m"),
    "built_change": ("m² built / 100 m cell", "JRC GHSL P2023A GHS_BUILT_S 2020 − 2000; focal mean", "2000 → 2020", "100 m"),
    "landcover": ("class code", "ESA WorldCover v200 class at point", "2021", "10 m → 30 m"),
    "dist_center": ("m", "Euclidean distance to district centre (config.CITY_CENTRE)", "-", "30 m grid"),
    "dist_main_road": ("m", "OSM highway=motorway/trunk/primary/secondary (Overpass)", _osm_date(), "vector → 30 m"),
    "dist_transport": ("m", "OSM bus_stop / public_transport / railway station / tram / metro", _osm_date(), "vector → 30 m"),
    "dist_school": ("m", "OSM amenity=school/college/university/kindergarten", _osm_date(), "vector → 30 m"),
    "dist_hospital": ("m", "OSM amenity=hospital/clinic", _osm_date(), "vector → 30 m"),
    "dist_park": ("m", "OSM leisure=park/garden/playground", _osm_date(), "vector → 30 m"),
    "dist_water": ("m", "OSM natural=water/coastline, waterway=river/stream/canal", _osm_date(), "vector → 30 m"),
}


def save_stack_meta(extra: dict | None = None):
    meta = {"bands": C.STACK_BANDS, "focal_radius_m": C.FOCAL_RADIUS_M, **(extra or {})}
    (C.LAYERS / "stack_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
