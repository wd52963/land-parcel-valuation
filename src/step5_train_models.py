"""STEP 5 - Train, tune and compare RandomForest / XGBoost / LightGBM with
spatial block cross-validation; explain the best model with SHAP.

Outputs: outputs/tuning_results.csv, outputs/model_comparison.{csv,md},
         outputs/figures/{shap_summary,shap_bar,obs_vs_pred,cv_blocks}.png,
         models/model_v1.joblib + models/registry.json, outputs/listing_predictions.csv
Usage:  python src/step5_train_models.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import model_utils as M  # noqa: E402


def main():
    raw = pd.read_csv(C.PROCESSED / "regression_dataset.csv")
    df, X, y, _ = M.prepare_training(raw)  # 1st-99th percentile trim; fit_bundle(raw) repeats it -> same rows
    groups = M.spatial_groups(df["x"], df["y"])
    print(f"n = {len(df)}, features = {X.shape[1]}, spatial blocks ({C.BLOCK_SIZE_M} m) = {len(set(groups))}")
    plot_blocks(df, groups)

    trials, best = [], {}
    for name in M.SEARCH_SPACES:
        for i, params in enumerate(M.tuning_trials(name, C.TUNING_ITER), 1):
            sp, oof = M.cross_validate(name, params, X, y, groups)
            trials.append({"model": name, "trial": i, "params": params,
                           **{f"spatial_{k}": v for k, v in sp.items()}})
            print(f"{name:12s} trial {i:2d}: spatial R²={sp['R2']:.3f} RMSE={sp['RMSE']:.0f}", flush=True)
            if name not in best or sp["RMSE"] < best[name]["sp"]["RMSE"]:
                best[name] = {"params": params, "sp": sp, "oof": oof, "trial": i}
        b = best[name]
        b["rnd"], _ = M.cross_validate(name, b["params"], X, y, None)  # random CV of the tuned model
        b["default"] = next(t for t in trials if t["model"] == name and t["trial"] == 1)
    plot_tuning(pd.DataFrame(trials))
    pd.DataFrame(trials).to_csv(C.OUTPUTS / "tuning_results.csv", index=False)

    comp = pd.DataFrame([{"Model": n, "Best trial": f'{b["trial"]} / {C.TUNING_ITER + 1}',
                          "Default R²": b["default"]["spatial_R2"], "Default RMSE": b["default"]["spatial_RMSE"],
                          "Spatial-CV R²": b["sp"]["R2"], "Spatial-CV RMSE (TL/m²)": b["sp"]["RMSE"],
                          "Spatial-CV MAE (TL/m²)": b["sp"]["MAE"], "Spatial-CV MAPE %": b["sp"]["MAPE_%"],
                          "Random-CV R²": b["rnd"]["R2"], "Random-CV RMSE (TL/m²)": b["rnd"]["RMSE"]}
                         for n, b in best.items()]).sort_values("Spatial-CV RMSE (TL/m²)")
    comp.to_csv(C.OUTPUTS / "model_comparison.csv", index=False)
    (C.OUTPUTS / "model_comparison.md").write_text(comp.round(3).to_markdown(index=False), encoding="utf-8")
    print("\n" + comp.round(3).to_string(index=False))

    win = comp.iloc[0]["Model"]
    b = best[win]
    bundle = M.fit_bundle(raw, win, b["params"], b["sp"], version=1,
                          note="initial model (spatial block CV)", extra={"comparison": comp.to_dict("records"),
                                 "oof_pred": dict(zip(df["id"], b["oof"]))})
    M.save_bundle(bundle)
    # listing-level out-of-fold predictions (honest values for the fair-price classes)
    out = df[["id", "latitude", "longitude", "unit_tl_m2", "imar_durumu", "m2"]].copy()
    out["pred_oof_tl_m2"] = b["oof"]
    out["ratio"] = out["unit_tl_m2"] / out["pred_oof_tl_m2"]
    out.to_csv(C.OUTPUTS / "listing_predictions.csv", index=False)
    residual_diagnostics(out)
    obs_vs_pred(out, win, b["sp"])
    explain(bundle, df)
    print(f"\nBest model: {win}  -> models/model_v1.joblib")


def residual_diagnostics(out=None):
    """Spatial autocorrelation of the out-of-fold residuals (is spatial structure left unexplained?)
    + empirical uncertainty of asking ÷ predicted. -> outputs/residual_diagnostics.json"""
    import json
    from esda.moran import Moran
    from libpysal.weights import KNN
    if out is None:
        out = pd.read_csv(C.OUTPUTS / "listing_predictions.csv")
        pts = pd.read_csv(C.PROCESSED / "regression_dataset.csv", usecols=["id", "x", "y"])
        out = out.merge(pts, on="id")
    elif "x" not in out:
        pts = pd.read_csv(C.PROCESSED / "regression_dataset.csv", usecols=["id", "x", "y"])
        out = out.merge(pts, on="id")
    res = np.log(out["unit_tl_m2"]) - np.log(out["pred_oof_tl_m2"])
    w = KNN.from_array(out[["x", "y"]].values, k=8)
    w.transform = "r"
    mi = Moran(res.values, w, permutations=999)
    r = out["ratio"]
    lo, hi = C.SUSPECT_RATIO
    ok = r[(r >= lo) & (r <= hi)]
    d = {"variable": "out-of-fold residual ln(asking) - ln(predicted)", "weights": "KNN k=8, row-standardised",
         "morans_I": round(float(mi.I), 4), "p_value": round(float(mi.p_sim), 4), "z_score": round(float(mi.z_sim), 3),
         "n": int(len(out)),
         "ratio_quantiles": {k: round(float(v), 3) for k, v in ok.quantile([.1, .25, .5, .75, .9]).items()},
         "share_within_15pct": round(float((abs(r - 1) <= .15).mean()), 3),
         "share_within_30pct": round(float((abs(r - 1) <= .30).mean()), 3),
         "n_check_data": int(((r < lo) | (r > hi)).sum())}
    (C.OUTPUTS / "residual_diagnostics.json").write_text(json.dumps(d, indent=2))
    print("residual diagnostics:", d)
    return d


def plot_tuning(t):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, g in t.groupby("model"):
        ax.plot(g["trial"], g["spatial_RMSE"], "o-", label=f"{name} (best {g['spatial_RMSE'].min():,.0f})", ms=4)
    ax.set_xlabel("Trial (1 = default parameters, 2.. = random search)")
    ax.set_ylabel("Spatial-CV RMSE (TL/m²)"); ax.set_title("Hyper-parameter tuning with spatial block CV")
    ax.legend(); fig.tight_layout(); fig.savefig(C.FIGURES / "tuning.png", dpi=130); plt.close(fig)


def plot_blocks(df, groups):
    fig, ax = plt.subplots(figsize=(7, 6))
    codes = pd.factorize(groups)[0]
    ax.scatter(df["x"], df["y"], c=codes % 20, cmap="tab20", s=12)
    ax.set_title(f"Spatial CV blocks ({C.BLOCK_SIZE_M / 1000:.0f} km) – {len(set(groups))} blocks, GroupKFold k={C.N_FOLDS}")
    ax.set_aspect("equal"); fig.tight_layout(); fig.savefig(C.FIGURES / "cv_blocks.png", dpi=130); plt.close(fig)


def obs_vs_pred(out, name, m):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(out["unit_tl_m2"], out["pred_oof_tl_m2"], s=12, alpha=.7)
    lim = [out[["unit_tl_m2", "pred_oof_tl_m2"]].min().min(), out[["unit_tl_m2", "pred_oof_tl_m2"]].max().max()]
    ax.plot(lim, lim, "k--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Observed TL/m²"); ax.set_ylabel("Predicted TL/m² (spatial out-of-fold)")
    ax.set_title(f"{name}: R²={m['R2']:.3f}, RMSE={m['RMSE']:.0f} TL/m²")
    fig.tight_layout(); fig.savefig(C.FIGURES / "obs_vs_pred.png", dpi=130); plt.close(fig)


def explain(bundle, df):
    X, _ = M.build_X(df, bundle["medians"])
    X = X[bundle["features"]]
    sv = shap.TreeExplainer(bundle["model"]).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(C.OUTPUTS / "shap_importance.csv")
    plt.figure(); shap.summary_plot(sv, X, show=False, max_display=20)
    plt.title(f"SHAP summary – {bundle['model_name']} (impact on ln TL/m²)")
    plt.tight_layout(); plt.savefig(C.FIGURES / "shap_summary.png", dpi=130); plt.close()
    plt.figure(); shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=20)
    plt.tight_layout(); plt.savefig(C.FIGURES / "shap_bar.png", dpi=130); plt.close()
    top = imp.index[:4]
    fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 3.5))
    for a, f in zip(np.atleast_1d(axes), top):
        a.scatter(X[f], sv[:, list(X.columns).index(f)], s=8); a.set_xlabel(f); a.set_ylabel("SHAP")
    fig.tight_layout(); fig.savefig(C.FIGURES / "shap_dependence.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
