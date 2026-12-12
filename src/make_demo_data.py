"""SYNTHETIC DEMO DATA - only for testing the pipeline and the app before the real
listings / GEE export exist. Everything produced here is FAKE and is flagged in
the app with a red 'DEMO DATA' banner. Replace with real data before submission:
  * data/layers/gee_features.tif  <- real export from gee/export_features.js
  * data/private/listings.csv     <- your manually collected listings
Usage:  python src/make_demo_data.py
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import LineString, Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402

rng = np.random.default_rng(0)


def smooth(shape, sigma):
    a = ndimage.gaussian_filter(rng.normal(size=shape), sigma)
    return (a - a.min()) / (a.max() - a.min())


def main():
    b = gpd.GeoSeries.from_xy([C.BBOX[0], C.BBOX[2]], [C.BBOX[1], C.BBOX[3]], crs=4326).to_crs(C.CRS_PROJECTED)
    x0, y0, x1, y1 = b.x.min(), b.y.min(), b.x.max(), b.y.max()
    res = C.GRID_RES_M
    W, H = int((x1 - x0) // res), int((y1 - y0) // res)
    tr = from_origin(x0, y1, res, res)
    cx, cy = F.to_projected([C.CITY_CENTRE[0]], [C.CITY_CENTRE[1]])
    gx, gy = F.grid_xy((H, W), tr)
    dc = np.hypot(gx - cx[0], gy - cy[0])
    urban = np.clip(1 - dc / 9000, 0, 1) * 0.7 + smooth((H, W), 25) * 0.3
    built = (urban + rng.normal(0, .15, (H, W)) > 0.55).astype("float32")
    bands = {
        "ndvi": 0.6 - 0.45 * urban + 0.1 * smooth((H, W), 8),
        "ndbi": -0.2 + 0.35 * urban + 0.05 * smooth((H, W), 8),
        "mndwi": -0.4 + 0.1 * smooth((H, W), 15),
        "viirs": 40 * urban ** 2 + rng.random((H, W)),
        "elevation": 950 + 250 * smooth((H, W), 60),
        "slope": 1 + 12 * smooth((H, W), 12),
        "built": built,
        "built_change": 3000 * urban * smooth((H, W), 20),
        "landcover": np.where(built > 0, 50, np.where(urban > .3, 30, 40)).astype("float32"),
    }
    prof = dict(driver="GTiff", width=W, height=H, count=len(C.GEE_BANDS), dtype="float32",
                crs=C.CRS_PROJECTED, transform=tr, nodata=-9999, compress="deflate")
    with rasterio.open(C.GEE_TIF, "w", **prof) as dst:
        for i, k in enumerate(C.GEE_BANDS, 1):
            dst.write(bands[k].astype("float32"), i); dst.set_band_description(i, k)
    rgb = np.stack([0.25 + 0.5 * urban, 0.45 - 0.2 * urban + 0.2 * bands["ndvi"], 0.3 + 0.3 * urban]) * 255
    with rasterio.open(C.LAYERS / "S2_RGB_DEMO.tif", "w", **{**prof, "count": 3, "dtype": "uint8", "nodata": None}) as d:
        d.write(np.clip(rgb, 0, 255).astype("uint8"))

    if not C.OSM_GPKG.exists():  # synthetic OSM only if the real download is missing
        for name, n in {"main_road": 6, "transport": 60, "school": 25, "hospital": 5, "park": 30, "water": 2}.items():
            if name in ("main_road", "water"):
                geoms = [LineString([(rng.uniform(x0, x1), y0), (rng.uniform(x0, x1), y1)]) for _ in range(n)]
            else:
                geoms = [Point(cx[0] + rng.normal(0, 4000), cy[0] + rng.normal(0, 4000)) for _ in range(n)]
            gpd.GeoDataFrame(geometry=geoms, crs=C.CRS_PROJECTED).to_file(C.OSM_GPKG, layer=name)

    F.build_stack()
    stack, _ = F.read_stack()
    # synthetic listings concentrated near the centre
    n = 320
    px = np.clip(cx[0] + rng.normal(0, 3500, n), x0 + 100, x1 - 100)
    py = np.clip(cy[0] + rng.normal(0, 3500, n), y0 + 100, y1 - 100)
    lon, lat = gpd.GeoSeries.from_xy(px, py, crs=C.CRS_PROJECTED).to_crs(4326).pipe(lambda s: (s.x, s.y))
    feats = F.sample_stack(lon.values, lat.values)
    imar = rng.choice(C.IMAR_CLASSES[:8], n, p=[.45, .07, .08, .1, .05, .03, .14, .08])
    m2 = np.round(np.exp(rng.normal(6.5, .8, n)))
    emsal = np.where(np.isin(imar, ["Tarla", "Bağ & Bahçe"]), np.nan, rng.choice([.3, .6, 1.0, 1.5, 2.0], n))
    mult = {"Konut": 1, "Ticari": 1.5, "Ticari + Konut": 1.35, "Villa": 1.1, "Sanayi": .8, "Turizm": 1.2,
            "Tarla": .18, "Bağ & Bahçe": .25}
    unit = (9000 * np.exp(-feats["dist_center"].values / 7000) + 1500 + 4000 * feats["builtup_share"].values
            - 400 * feats["slope"].values / 5 + 2500 * np.exp(-feats["dist_main_road"].values / 800))
    unit = unit * np.array([mult[i] for i in imar]) * (1 + 0.25 * np.nan_to_num(emsal, nan=0))
    unit *= m2 ** -0.08 * 2 * np.exp(rng.normal(0, .18, n))
    dates = pd.to_datetime(C.LISTING_COLLECTION_PERIOD[0]) + pd.to_timedelta(rng.integers(0, 50, n), "D")
    df = pd.DataFrame({
        "ilan_no": [f"DEMO{100000 + i}" for i in range(n)], "ilan_tarihi": dates.strftime("%Y-%m-%d"),
        "url": [f"https://example.com/demo/{i}" for i in range(n)],
        "collection_date": dates.strftime("%Y-%m-%d"),
        "latitude": lat.round(6), "longitude": lon.round(6), "imar_durumu": imar, "m2": m2,
        "fiyat_tl": np.round(unit * m2, -3), "kaks_emsal": emsal,
        "gabari": np.where(np.isnan(emsal), np.nan, rng.choice([6.5, 9.5, 12.5, 15.5], n)),
        "tapu_durumu": rng.choice(C.TAPU_CLASSES[:3], n, p=[.7, .2, .1]),
        "kimden": rng.choice(C.KIMDEN_CLASSES[:2], n, p=[.35, .65]), "mahalle": "", "notes": "SYNTHETIC"})
    df.to_csv(C.RAW_LISTINGS, index=False, encoding="utf-8-sig")
    C.DEMO_FLAG.write_text("synthetic demo data")
    print(f"DEMO data written: {C.GEE_TIF.name}, {C.RAW_LISTINGS.name} ({n} fake listings)")


if __name__ == "__main__":
    main()
