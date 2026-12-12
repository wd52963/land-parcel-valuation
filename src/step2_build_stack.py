"""STEP 2 - Build the local feature stack (feature_stack.tif) from the GEE export
(data/layers/gee_features.tif) and the OSM layers, and make the annotated
Sentinel-2 RGB study-area figure.

Usage:  python src/step2_build_stack.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import rasterio

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402


def s2_figure():
    """Study-area Sentinel-2 RGB with the image date annotated (date read from file name)."""
    cands = sorted(C.LAYERS.glob("S2_RGB_*.tif")) or ([C.S2_RGB_TIF] if C.S2_RGB_TIF.exists() else [])
    if not cands:
        print("! No Sentinel-2 RGB export found (S2_RGB_<date>.tif) - skipping figure")
        return
    path = cands[-1]
    m = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
    img_date = m.group(1) if m else "see GEE console"
    with rasterio.open(path) as src:
        rgb = src.read([1, 2, 3]).astype("float32")
        ext = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
    rgb = np.moveaxis(rgb, 0, -1)
    lo, hi = np.nanpercentile(rgb, (2, 98))
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(rgb, extent=ext)
    ax.set_title(f"Study area: {C.STUDY_AREA_NAME}\nSentinel-2 L2A true-colour (B4,B3,B2) – image date {img_date}")
    ax.text(0.01, 0.01, f"Image date: {img_date}  |  Source: Copernicus Sentinel-2 via Google Earth Engine",
            transform=ax.transAxes, color="white", fontsize=9, bbox=dict(facecolor="black", alpha=.6))
    ax.set_xlabel(f"Easting (m, {C.CRS_PROJECTED})"); ax.set_ylabel("Northing (m)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "study_area_sentinel2.png", dpi=150); plt.close(fig)
    # JPEG used as OFFLINE basemap in the web app (max ~2000 px, enough for display) + its WGS84 bounds
    step = max(1, int(np.ceil(max(rgb.shape[:2]) / 1600)))
    plt.imsave(C.LAYERS / "s2_rgb_basemap.jpg", rgb[::step, ::step], pil_kwargs={"quality": 85})
    (C.LAYERS / "s2_rgb_basemap.png").unlink(missing_ok=True)  # older, larger format
    b = F.gpd.GeoSeries.from_xy([ext[0], ext[1]], [ext[2], ext[3]], crs=C.CRS_PROJECTED).to_crs(4326)
    (C.LAYERS / "s2_rgb_bounds.json").write_text(
        json.dumps([[float(b.y.min()), float(b.x.min())], [float(b.y.max()), float(b.x.max())]]))
    (C.LAYERS / "s2_date.txt").write_text(img_date)
    print("Sentinel-2 figure done, image date", img_date)


def main():
    if not C.GEE_TIF.exists():
        sys.exit(f"Missing {C.GEE_TIF}. Run gee/export_features.js in the GEE Code Editor and download "
                 "the exported GeoTIFF from Google Drive into data/layers/.")
    F.build_stack()
    F.save_stack_meta()
    s2_figure()
    with rasterio.open(C.STACK_TIF) as src:
        print(f"feature_stack.tif: {src.count} bands, {src.width}x{src.height} cells @ {src.res[0]:.0f} m")


if __name__ == "__main__":
    main()
