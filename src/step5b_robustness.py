"""STEP 5b - How accurate is the model really? Stricter tests than the tuning score of step 5.

  nested   : model type + hyper-parameters are chosen again inside every outer training fold, so the
             test blocks never influence the choice (removes the optimism of tuning and scoring on the same folds)
  blocks   : the final model settings with 2 / 5 / 10 km blocks, each with 10 random fold assignments
             (larger blocks = predicting farther away from known listings)
  baseline : distance-weighted mean of the 8 nearest listings, farmland and other land kept apart
Output: outputs/robustness.json
Usage:  python src/step5b_robustness.py      (a few minutes)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import model_utils as M  # noqa: E402


def fit_predict(name, params, X, y, tr, te):
    return M.make_model(name, params, n_jobs=1).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])


def best_inner(k, name, X, y, g, tr):
    """Best configuration of one model type, judged only on the outer training part."""
    inner = list(GroupKFold(4).split(X.iloc[tr], y[tr], g[tr]))
    best = (np.inf, None)
    for params in M.tuning_trials(name, C.TUNING_ITER):
        oof = np.zeros(len(tr))
        for a, b in inner:
            oof[b] = fit_predict(name, params, X, y, tr[a], tr[b])
        rmse = float(np.sqrt(np.mean((np.exp(oof) - np.exp(y[tr])) ** 2)))
        if rmse < best[0]:
            best = (rmse, params)
    return k, name, *best


def random_blocks(name, params, X, y, g, seed):
    u = np.unique(g)
    fold = pd.Series(np.random.default_rng(seed).permutation(len(u)) % C.N_FOLDS, index=u)[g].values
    oof = np.zeros(len(y))
    for k in range(C.N_FOLDS):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        oof[te] = fit_predict(name, params, X, y, tr, te)
    return M.metrics(np.exp(y), np.exp(oof))


def main():
    df, X, y, _ = M.prepare_training(pd.read_csv(C.PROCESSED / "regression_dataset.csv"))
    g = M.spatial_groups(df["x"], df["y"])
    b = M.load_bundle(1)
    outer = list(GroupKFold(C.N_FOLDS).split(X, y, g))
    run = Parallel(n_jobs=max(1, min(6, (os.cpu_count() or 2) - 2)))

    found = run(delayed(best_inner)(k, n, X, y, g, tr) for n in M.SEARCH_SPACES for k, (tr, _) in enumerate(outer))
    oof, chosen = np.zeros(len(y)), []
    for k, (tr, te) in enumerate(outer):
        _, name, _, params = min((f for f in found if f[0] == k), key=lambda f: f[2])
        oof[te] = fit_predict(name, params, X, y, tr, te)
        chosen.append(name)
    res = {"n": len(y), "nested": {**M.metrics(np.exp(y), np.exp(oof)), "chosen_models": chosen}, "blocks": {}}

    for size in (2000, 5000, 10000):
        gs = M.spatial_groups(df["x"], df["y"], size)
        r = pd.DataFrame(run(delayed(random_blocks)(b["model_name"], b["params"], X, y, gs, s) for s in range(10)))
        res["blocks"][f"{size // 1000} km"] = {"n_blocks": len(set(gs)), "R2_mean": r["R2"].mean(), "R2_min": r["R2"].min(),
                                               "R2_max": r["R2"].max(), "RMSE_mean": r["RMSE"].mean()}
    Z = np.c_[df["x"] / 1000, df["y"] / 1000, (df["imar_durumu"] == "Tarla") * 10.0]
    for tr, te in outer:
        oof[te] = KNeighborsRegressor(8, weights="distance").fit(Z[tr], y[tr]).predict(Z[te])
    res["baseline_nearest_listings"] = M.metrics(np.exp(y), np.exp(oof))
    (C.OUTPUTS / "robustness.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
