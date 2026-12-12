"""Report figure for the DSS retraining function, made with REAL data (no model files are changed).

Simulates what happens in the app's "Upload & retrain" tab when new listings arrive:
  before = current model settings trained WITHOUT the N most recently posted listings
  after  = the same model after those N listings are added (= the uploaded data)
Both models predict the same grid; the figure shows both price indices and the % change.

    python tools/retrain_figure.py          -> outputs/figures/app_retrain_before_after.png
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402
from src import model_utils as M  # noqa: E402

N_NEW = 30


def main():
    cur = M.load_bundle()
    df = M.assemble_training_data()
    dates = pd.read_csv(C.PROCESSED / "value_points.csv", usecols=["id", "ilan_tarihi"])
    df = df.merge(dates, on="id", how="left")
    newest = df.sort_values("ilan_tarihi", na_position="first").tail(N_NEW)["id"]
    old_df = df[~df["id"].isin(newest)].drop(columns="ilan_tarihi")
    all_df = df.drop(columns="ilan_tarihi")
    kw = dict(name=cur["model_name"], params=cur["params"], cv_metrics=cur["metrics_spatial_cv"])
    before_b = M.fit_bundle(old_df, version=cur["version"], **kw)
    after_b = M.fit_bundle(all_df, version=cur["version"] + 1, **kw)
    stack, profile = F.read_stack(res=C.APP_GRID_RES_M)
    ref = {"imar_durumu": cur["reference"]["imar_durumu"]}
    before = M.predict_grid(before_b, stack, profile, ref)
    after = M.predict_grid(after_b, stack, profile, ref)

    cmap = matplotlib.colors.ListedColormap(C.INDEX_COLORS)
    fig, ax = plt.subplots(1, 3, figsize=(16, 6))
    for a, arr, t in [(ax[0], before, f"Before – trained on {len(old_df)} listings"),
                      (ax[1], after, f"After upload of {N_NEW} newest listings ({len(all_df)})")]:
        im = a.imshow(C.index_class(arr / np.nanmedian(arr) * 100), cmap=cmap, vmin=-0.5,
                      vmax=len(C.INDEX_CLASSES) - 0.5, interpolation="nearest")
        a.set_title(f"Price index {t}\n(median {np.nanmedian(arr):,.0f} TL/m² = 100)", fontsize=10)
        cb = fig.colorbar(im, ax=a, fraction=.046, ticks=range(len(C.INDEX_CLASSES)))
        cb.ax.set_yticklabels([c[0] for c in C.INDEX_CLASSES], fontsize=7)
    ch = (after - before) / before * 100
    lim = max(np.nanpercentile(np.abs(ch), 98), 0.5)
    im = ax[2].imshow(ch, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[2].set_title("Change in predicted TL/m² (%)", fontsize=10)
    fig.colorbar(im, ax=ax[2], fraction=.046)
    for a in ax:
        a.set_axis_off()
    fig.suptitle(f"Retraining with uploaded listings ({cur['model_name']}, {C.APP_GRID_RES_M} m display grid)")
    fig.tight_layout()
    out = C.FIGURES / "app_retrain_before_after.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"{out.name}: median {np.nanmedian(before):,.0f} -> {np.nanmedian(after):,.0f} TL/m², "
          f"median |change| {np.nanmedian(np.abs(ch)):.1f}%")


if __name__ == "__main__":
    main()
