"""STEP 6 - Predict land value (TL/m²) on the 30 m grid with the best model and
make the land price index map (study-area median = 100).

Usage:  python src/step6_value_map.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402
from src import model_utils as M  # noqa: E402


def main():
    b = M.load_bundle()
    pred, index, med = M.run_value_mapping(b)
    with rasterio.open(C.OUTPUTS / "value_map_tl_m2.tif") as src:
        ext = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
    ref = b["reference"]
    low = low_confidence(b, F.read_stack()[1])
    sub = f"reference parcel: {ref['imar_durumu']}, {ref['m2']:.0f} m², emsal {ref['emsal']:.2f}"
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    im = axes[0].imshow(pred, extent=ext, cmap="magma_r",
                        vmin=np.nanpercentile(pred, 2), vmax=np.nanpercentile(pred, 98))
    plt.colorbar(im, ax=axes[0], label="Predicted TL/m²")
    axes[0].set_title(f"Land value map ({b['model_name']} v{b['version']}, {C.GRID_RES_M} m grid)\n{sub}")
    cmap = matplotlib.colors.ListedColormap(C.INDEX_COLORS)
    im = axes[1].imshow(C.index_class(index), extent=ext, cmap=cmap, vmin=-0.5, vmax=len(C.INDEX_COLORS) - 0.5,
                        interpolation="nearest")
    cb = plt.colorbar(im, ax=axes[1], ticks=range(len(C.INDEX_CLASSES)))
    cb.ax.set_yticklabels([c[0] for c in C.INDEX_CLASSES]); cb.set_label("Price index class (median = 100)")
    shares = np.bincount(C.index_class(index)[np.isfinite(index)].astype(int), minlength=5) / np.isfinite(index).sum()
    print("index class shares:", {c[0]: f"{s:.0%}" for c, s in zip(C.INDEX_CLASSES, shares)})
    axes[1].set_title(f"Land price index – median {med:,.0f} TL/m² = 100")
    for a in axes:
        fade(a, low & np.isfinite(pred), ext)
        a.set_axis_off()
    fig.text(0.5, 0.01, f"Faded: more than {C.LOW_CONF_DIST_M / 1000:.0f} km from every listing (low confidence). "
             "Blank: outside the district, or water.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(C.FIGURES / "value_map.png", dpi=150); plt.close(fig)
    print(f"value map done: median {med:,.0f} TL/m², range {np.nanmin(pred):,.0f}–{np.nanmax(pred):,.0f}")
    imar_maps(b, ext)


def low_confidence(b, profile):
    pts = pd.read_csv(C.PROCESSED / "regression_dataset.csv", usecols=["x", "y"])
    return F.listing_distance(profile, pts[["x", "y"]]) > C.LOW_CONF_DIST_M


def fade(ax, mask, ext):
    """White veil over the cells of mask."""
    veil = np.ones((*mask.shape, 4)); veil[..., 3] = mask * 0.6
    ax.imshow(veil, extent=ext, interpolation="nearest")


def imar_maps(b, ext):
    """Same location, different zoning: value maps for the most common imar classes (shared log colour scale)."""
    pts = pd.read_csv(C.PROCESSED / "value_points.csv")
    classes = [c for c in pts["imar_durumu"].value_counts().index if c != "Diğer"][:3]
    stack, profile = F.read_stack(res=C.APP_GRID_RES_M)
    low = low_confidence(b, profile)
    maps = {c: M.predict_grid(b, stack, profile, {"imar_durumu": c}) for c in classes}
    allv = np.concatenate([m[np.isfinite(m)] for m in maps.values()])
    norm = matplotlib.colors.LogNorm(*np.nanpercentile(allv, [2, 98]))
    fig, axes = plt.subplots(1, len(classes), figsize=(6 * len(classes), 6.5))
    for a, (c, m) in zip(np.atleast_1d(axes), maps.items()):
        im = a.imshow(m, extent=ext, cmap="magma_r", norm=norm)
        n = int((pts["imar_durumu"] == c).sum())
        fade(a, low & np.isfinite(m), ext)
        a.set_title(f"{c} (n = {n} listings)\nmedian {np.nanmedian(m):,.0f} TL/m²")
        a.set_axis_off()
    fig.colorbar(im, ax=axes, shrink=0.8, label="Predicted TL/m² (log scale)")
    fig.suptitle("Predicted land value by zoning status (same parcel size, all other attributes fixed)")
    fig.savefig(C.FIGURES / "value_map_by_imar.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    print("value_map_by_imar.png:", {c: round(float(np.nanmedian(m))) for c, m in maps.items()})


if __name__ == "__main__":
    main()
