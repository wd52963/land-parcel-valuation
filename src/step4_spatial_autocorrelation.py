"""STEP 4 - Global Moran's I + LISA cluster map of land value (ln unit_tl_m2).

Usage:  python src/step4_spatial_autocorrelation.py
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def main(k=8):
    g = gpd.read_file(C.PROCESSED / "value_points.gpkg").to_crs(C.CRS_PROJECTED)
    y = np.log(g["unit_tl_m2"].values)
    w = KNN.from_dataframe(g, k=k)
    w.transform = "r"
    mi = Moran(y, w, permutations=999)
    lisa = Moran_Local(y, w, permutations=999, seed=C.RANDOM_STATE)
    labels = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
    g["lisa"] = [labels[q] if p < 0.05 else "Not significant" for q, p in zip(lisa.q, lisa.p_sim)]
    g["lisa_I"], g["lisa_p"] = lisa.Is, lisa.p_sim
    g[["id", "unit_tl_m2", "lisa", "lisa_I", "lisa_p", "geometry"]].to_file(
        C.OUTPUTS / "lisa_clusters.gpkg", driver="GPKG")
    res = {"weights": f"KNN k={k}, row-standardised", "variable": "ln(unit_tl_m2)",
           "morans_I": round(float(mi.I), 4), "expected_I": round(float(mi.EI), 4),
           "z_score": round(float(mi.z_sim), 3), "p_value": float(mi.p_sim), "permutations": 999,
           "lisa_counts": g["lisa"].value_counts().to_dict()}
    (C.OUTPUTS / "morans_i.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    colors = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61",
              "Low-High": "#abd9e9", "Not significant": "#d9d9d9"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    g.plot(column=np.log(g["unit_tl_m2"]), cmap="viridis", markersize=18, legend=True, ax=axes[0],
           legend_kwds={"label": "ln(TL/m²)"})
    axes[0].set_title(f"Land value  |  Global Moran's I = {mi.I:.3f} (p = {mi.p_sim:.3f})")
    for lab, col in colors.items():
        sub = g[g["lisa"] == lab]
        if len(sub):
            sub.plot(ax=axes[1], color=col, markersize=20, label=f"{lab} ({len(sub)})", edgecolor="k", linewidth=.2)
    axes[1].legend(loc="lower right"); axes[1].set_title("LISA cluster map (p < 0.05, 999 perm.)")
    for a in axes:
        a.set_axis_off()
    fig.suptitle(f"Spatial autocorrelation of land value – {C.STUDY_AREA_NAME}")
    fig.tight_layout(); fig.savefig(C.FIGURES / "morans_lisa.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
