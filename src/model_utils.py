"""Shared modelling code used by the pipeline scripts AND the web app
(retraining from uploaded data uses exactly the same functions)."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402

# --------------------------------------------------------------------------- parsing
_TR = str.maketrans("İIıŞşĞğÜüÖöÇç", "iiissgguuoocc")


def _norm(s) -> str:
    return re.sub(r"[^a-z+&]", "", str(s).translate(_TR).lower())


# keyword rules for spellings used by different listing sites (emlakjet, sahibinden, hepsiemlak)
# checked in order; every keyword of a rule must appear in the normalised text
KEYWORD_RULES = [
    (("konut", "ticari"), "Ticari + Konut"), (("bag",), "Bağ & Bahçe"), (("bahce",), "Bağ & Bahçe"),
    (("depo",), "Depo & Antrepo"), (("antrepo",), "Depo & Antrepo"), (("sanayi",), "Sanayi"),
    (("turizm",), "Turizm"), (("villa",), "Villa"), (("tarla",), "Tarla"), (("ticari",), "Ticari"),
    (("konut",), "Konut"),
    (("mustakil",), "Müstakil Parsel"), (("hisse",), "Hisseli Tapu"), (("irtifak",), "Kat İrtifakı"),
    (("tahsis",), "Tahsis Tapu"), (("zilliyet",), "Zilliyet"),
    (("sahib",), "Sahibinden"), (("emlak",), "Emlak Ofisinden"), (("ofis",), "Emlak Ofisinden"),
    (("insaat",), "İnşaat Firmasından"), (("banka",), "Bankadan"),
]


def norm_category(v, classes, default):
    if pd.isna(v) or str(v).strip() == "":
        return default
    n = _norm(v)
    for c in classes:
        if _norm(c) == n:
            return c
    for keys, target in KEYWORD_RULES:
        if target in classes and all(k in n for k in keys):
            return target
    for c in classes:  # partial match e.g. "Konut Alanı" -> Konut
        if _norm(c) and (_norm(c) in n or n in _norm(c)):
            return c
    return default


def parse_tr_number(v):
    """'1.250.000 TL' -> 1250000 ; '1.250,50' -> 1250.5 ; 1250 -> 1250."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = re.sub(r"[^\d.,]", "", str(v))
    if not s:
        return np.nan
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif s.count(".") >= 1 and all(len(p) == 3 for p in s.split(".")[1:]):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_decimal(v):
    """Emsal / gabari: '0,30' -> 0.3 ; 'Belirtilmemiş' -> NaN."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = re.sub(r"[^\d.,]", "", str(v)).replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["m2"] = df["m2"].map(parse_tr_number)
    df["fiyat_tl"] = df["fiyat_tl"].map(parse_tr_number)
    df["emsal"] = df["kaks_emsal"].map(parse_decimal) if "kaks_emsal" in df else np.nan
    df["gabari"] = df["gabari"].map(parse_decimal) if "gabari" in df else np.nan
    df["imar_durumu"] = df["imar_durumu"].map(lambda v: norm_category(v, C.IMAR_CLASSES, "Diğer"))
    df["tapu_durumu"] = df.get("tapu_durumu", pd.Series(index=df.index)).map(
        lambda v: norm_category(v, C.TAPU_CLASSES, "Belirtilmemiş"))
    df["kimden"] = df.get("kimden", pd.Series(index=df.index)).map(
        lambda v: norm_category(v, C.KIMDEN_CLASSES, "Emlak Ofisinden"))
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]
    return df


def drop_reposts(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per parcel that was advertised more than once: same price and area within C.REPOST_DIST_M.
    The newest advert is kept (the first row when there are no dates). Needs x, y in metres."""
    d = df.sort_values("ilan_tarihi", ascending=False, kind="stable") if "ilan_tarihi" in df else df
    drop = []
    for _, g in d.groupby([d["m2"].round(1), (d["unit_tl_m2"] * d["m2"]).round(-1)]):
        kept = []
        for i, x, y in zip(g.index, g["x"], g["y"]):
            if any(np.hypot(x - a, y - b) <= C.REPOST_DIST_M for a, b in kept):
                drop.append(i)
            else:
                kept.append((x, y))
    return df.drop(index=drop).reset_index(drop=True)


REQUIRED_COLS = ["latitude", "longitude", "imar_durumu", "m2", "fiyat_tl"]


def validate_listings(df: pd.DataFrame) -> list[str]:
    """Column + coordinate validation with readable messages (used by the app)."""
    errs = []
    miss = [c for c in REQUIRED_COLS if c not in df.columns]
    if miss:
        return [f"Missing required column(s): {', '.join(miss)}. Download the template."]
    lon0, lat0, lon1, lat1 = C.BBOX
    lo, hi = label_bounds()
    for i, r in df.iterrows():
        row = i + 2  # spreadsheet row number (header = row 1)
        if pd.isna(r["latitude"]) or pd.isna(r["longitude"]):
            errs.append(f"Row {row}: latitude/longitude missing or not numeric.")
        elif not (lat0 <= r["latitude"] <= lat1 and lon0 <= r["longitude"] <= lon1):
            if lon0 <= r["latitude"] <= lon1 and lat0 <= r["longitude"] <= lat1:
                errs.append(f"Row {row}: latitude and longitude look swapped.")
            else:
                errs.append(f"Row {row}: point ({r['latitude']:.5f}, {r['longitude']:.5f}) is outside "
                            f"the study area {C.STUDY_AREA_NAME} (lat {lat0}–{lat1}, lon {lon0}–{lon1}).")
        if not (r["m2"] > 0):
            errs.append(f"Row {row}: m2 must be a positive number.")
        if not (r["fiyat_tl"] > 0):
            errs.append(f"Row {row}: fiyat_tl must be a positive number.")
        elif r["m2"] > 0 and not (lo <= r["fiyat_tl"] / r["m2"] <= hi):
            errs.append(f"Row {row}: unit price {r['fiyat_tl'] / r['m2']:,.0f} TL/m² is outside the range used for "
                        f"training ({lo:,.0f}–{hi:,.0f} TL/m², 1st–99th percentile of the collected listings); "
                        "check m2 and fiyat_tl.")
    return errs


# --------------------------------------------------------------------------- design matrix
def feature_names() -> list[str]:
    cols = C.AD_NUMERIC + C.STACK_BANDS
    for k, classes in C.AD_CATEGORICAL.items():
        cols += [f"{k}={c}" for c in classes]
    return cols


def build_X(df: pd.DataFrame, medians: dict | None = None):
    X = pd.DataFrame(index=df.index)
    X["log_area"] = np.log(df["m2"].astype(float))
    X["emsal"] = df["emsal"].astype(float)
    X["gabari"] = df["gabari"].astype(float)
    for b in C.STACK_BANDS:
        X[b] = df[b].astype(float)
    for k, classes in C.AD_CATEGORICAL.items():
        for c in classes:
            X[f"{k}={c}"] = (df[k] == c).astype(float)
    if medians is None:
        medians = X.median(numeric_only=True).to_dict()
    X = X.fillna(medians).fillna(0)
    return X[feature_names()], medians


def spatial_groups(x, y, size=C.BLOCK_SIZE_M):
    return (np.floor(np.asarray(x) / size).astype(int).astype(str) + "_" +
            np.floor(np.asarray(y) / size).astype(int).astype(str))


# --------------------------------------------------------------------------- models
# Randomized hyper-parameter search spaces (sampled with sklearn ParameterSampler).
# Trial 1 of every model = library defaults (baseline), then N random configurations.
SEARCH_SPACES = {
    "RandomForest": {"n_estimators": [200, 300, 500, 800], "max_depth": [None, 8, 12, 16, 24],
                     "min_samples_leaf": [1, 2, 3, 5, 8], "max_features": [1.0, 0.7, 0.5, 0.33, "sqrt"]},
    "XGBoost": {"n_estimators": [200, 400, 600, 900, 1200], "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
                "max_depth": [2, 3, 4, 5, 6, 8], "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0], "min_child_weight": [1, 3, 5, 10],
                "reg_lambda": [0.5, 1.0, 2.0, 5.0]},
    "LightGBM": {"n_estimators": [200, 400, 600, 900, 1200], "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
                 "num_leaves": [4, 7, 15, 31, 63], "min_child_samples": [5, 8, 10, 20, 30],
                 "subsample": [0.6, 0.7, 0.8, 1.0], "subsample_freq": [1],
                 "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0], "reg_lambda": [0.0, 0.5, 1.0, 2.0, 5.0]},
}
DEFAULT_PARAMS = {"RandomForest": {"n_estimators": 300}, "XGBoost": {"n_estimators": 300},
                  "LightGBM": {"n_estimators": 300}}


def tuning_trials(name, n_iter):
    from sklearn.model_selection import ParameterSampler
    sampled = list(ParameterSampler(SEARCH_SPACES[name], n_iter=n_iter, random_state=C.RANDOM_STATE))
    return [DEFAULT_PARAMS[name]] + [{k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}
                                     for p in sampled]


def make_model(name: str, params: dict, n_jobs: int = -1):
    if name == "RandomForest":
        return RandomForestRegressor(random_state=C.RANDOM_STATE, n_jobs=n_jobs, **params)
    if name == "XGBoost":
        return XGBRegressor(random_state=C.RANDOM_STATE, n_jobs=n_jobs, tree_method="hist", **params)
    if name == "LightGBM":
        return LGBMRegressor(random_state=C.RANDOM_STATE, n_jobs=n_jobs, verbose=-1, **params)
    raise ValueError(name)


def metrics(y_true_tl, y_pred_tl) -> dict:
    return {"R2": float(r2_score(y_true_tl, y_pred_tl)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true_tl, y_pred_tl))),
            "MAE": float(mean_absolute_error(y_true_tl, y_pred_tl)),
            "MAPE_%": float(np.mean(np.abs(y_pred_tl - y_true_tl) / y_true_tl) * 100)}


def cross_validate(name, params, X, y_log, groups=None, n_splits=C.N_FOLDS):
    """Returns metrics in TL/m² (back-transformed) + out-of-fold predictions."""
    oof = np.zeros(len(y_log))
    if groups is not None:
        n = min(n_splits, len(np.unique(groups)))
        splits = GroupKFold(n_splits=n).split(X, y_log, groups)
    else:
        splits = KFold(n_splits, shuffle=True, random_state=C.RANDOM_STATE).split(X)
    for tr, te in splits:
        m = make_model(name, params).fit(X.iloc[tr], y_log[tr])
        oof[te] = m.predict(X.iloc[te])
    return metrics(np.exp(y_log), np.exp(oof)), np.exp(oof)


def label_bounds() -> tuple[float, float]:
    """Plausible TL/m² range = 1st-99th percentile of the ORIGINAL collected listings.
    Fixed, so that uploaded listings can never push original listings out of the training data."""
    base = pd.read_csv(C.PROCESSED / "regression_dataset.csv", usecols=["unit_tl_m2"])["unit_tl_m2"].dropna()
    lo, hi = base.quantile([0.01, 0.99])
    return float(lo), float(hi)


def prepare_training(df: pd.DataFrame):
    df = df.dropna(subset=["unit_tl_m2", "x", "y"]).copy()
    lo, hi = label_bounds()  # trim extreme typos / outliers (fixed limits, see label_bounds)
    df = df[(df["unit_tl_m2"] >= lo) & (df["unit_tl_m2"] <= hi)]
    X, med = build_X(df)
    return df, X, np.log(df["unit_tl_m2"].values), med


def fit_bundle(df, name, params, cv_metrics, version, note="", extra=None):
    df, X, y, med = prepare_training(df)
    model = make_model(name, params).fit(X, y)
    ref = reference_parcel(df)
    bundle = dict(model=model, model_name=name, params=params, features=list(X.columns), medians=med,
                  metrics_spatial_cv=cv_metrics, n_train=len(df), version=version,
                  trained_at=datetime.now().strftime("%Y-%m-%d %H:%M"), reference=ref, note=note,
                  **(extra or {}))
    return bundle


def reference_parcel(df) -> dict:
    """Typical parcel used for the value map (most common imar / median attributes)."""
    return {"imar_durumu": "Konut" if (df["imar_durumu"] == "Konut").any() else df["imar_durumu"].mode()[0],
            "m2": float(df["m2"].median()),
            "emsal": float(df["emsal"].median()) if df["emsal"].notna().any() else 1.0,
            "gabari": float(df["gabari"].median()) if df["gabari"].notna().any() else 9.5,
            "tapu_durumu": "Müstakil Parsel", "kimden": "Emlak Ofisinden"}


def predict_df(bundle, df: pd.DataFrame) -> np.ndarray:
    X, _ = build_X(df, bundle["medians"])
    return np.exp(bundle["model"].predict(X[bundle["features"]]))


# --------------------------------------------------------------------------- fair-price range
def usable_ratios(ratio: pd.Series) -> pd.Series:
    """asking ÷ out-of-fold prediction without the implausible 'Check data' cases."""
    return ratio[ratio.between(*C.SUSPECT_RATIO)]


def fair_range(ratios: pd.Series, coverage: float = C.FAIR_COVERAGE) -> tuple[float, float]:
    """Ratios containing the middle `coverage` share of the listings: a price is only called under- or
    overpriced when it deviates more than the model's own typical error."""
    lo, hi = ratios.quantile([(1 - coverage) / 2, (1 + coverage) / 2])
    return float(lo), float(hi)


def price_label(r: float, rng: tuple[float, float]) -> str:
    if not C.SUSPECT_RATIO[0] <= r <= C.SUSPECT_RATIO[1]:
        return "Check data"  # far outside the model's error -> probably a share price, typo or special case
    return "Underpriced" if r < rng[0] else ("Overpriced" if r > rng[1] else "Fair")


# --------------------------------------------------------------------------- registry
def load_registry() -> dict:
    if C.REGISTRY.exists():
        return json.loads(C.REGISTRY.read_text(encoding="utf-8"))
    return {"current": None, "versions": []}


def save_bundle(bundle) -> str:
    reg = load_registry()
    v = bundle["version"]
    joblib.dump(bundle, C.MODELS / f"model_v{v}.joblib", compress=3)
    reg["versions"] = [e for e in reg["versions"] if e["version"] != v] + [{
        "version": v, "model": bundle["model_name"], "trained_at": bundle["trained_at"],
        "n_train": bundle["n_train"], **{f"cv_{k}": round(val, 4) for k, val in bundle["metrics_spatial_cv"].items()},
        "note": bundle.get("note", "")}]
    reg["current"] = v
    C.REGISTRY.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    return v


def load_bundle(version=None):
    reg = load_registry()
    v = version or reg["current"]
    return joblib.load(C.MODELS / f"model_v{v}.joblib") if v else None


# --------------------------------------------------------------------------- grid prediction
def predict_grid(bundle, stack: dict, profile, ref: dict | None = None, overrides: dict | None = None):
    """Predict TL/m² for a reference parcel in every grid cell inside the district, except water (others = NaN).
    overrides = replaced stack bands."""
    ref = {**bundle["reference"], **(ref or {})}
    shape = (profile["height"], profile["width"])
    layers = {**stack, **(overrides or {})}
    bands = {b: np.asarray(layers[b]).ravel() for b in C.STACK_BANDS}  # views, no copy
    valid = F.valued_mask(layers["landcover"], profile).ravel()
    for a in bands.values():
        valid &= ~np.isnan(a)
    out = np.full(valid.size, np.nan, dtype="float32")
    idx = np.flatnonzero(valid)
    # predict in chunks: rows are independent (fixed medians / classes), so the result is identical,
    # but peak memory stays small enough for a 1 GB hosting container
    for s in range(0, idx.size, PREDICT_CHUNK):
        ii = idx[s:s + PREDICT_CHUNK]
        chunk = pd.DataFrame({b: a[ii] for b, a in bands.items()})
        for k, v in ref.items():
            chunk[k] = v
        out[ii] = predict_df(bundle, chunk)
    return out.reshape(shape)


PREDICT_CHUNK = 250_000


def write_raster(arr, profile, path, **tags):
    p = profile.copy()
    p.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype("float32"), 1)
        dst.update_tags(**tags)


def run_value_mapping(bundle, out_dir: Path = C.OUTPUTS):
    stack, profile = F.read_stack()
    pred = predict_grid(bundle, stack, profile)
    med = np.nanmedian(pred)
    index = pred / med * 100
    write_raster(pred, profile, out_dir / "value_map_tl_m2.tif", MODEL_VERSION=bundle["version"])
    write_raster(index, profile, out_dir / "price_index.tif", MODEL_VERSION=bundle["version"])
    return pred, index, med


# --------------------------------------------------------------------------- retraining (DSS)
def assemble_training_data() -> pd.DataFrame:
    """Base public dataset + uploaded listings, with spatial features re-sampled from the
    CURRENT feature stack (so uploaded feature layers are taken into account)."""
    base = pd.read_csv(C.PROCESSED / "regression_dataset.csv")
    up_path = C.UPLOADS / "new_listings.csv"
    if up_path.exists():
        base = pd.concat([base, pd.read_csv(up_path)], ignore_index=True)
    keep = ["id", "latitude", "longitude", "unit_tl_m2", "m2", "emsal", "gabari",
            "imar_durumu", "tapu_durumu", "kimden"]
    base = base[keep]
    feats = F.sample_stack(base["longitude"].values, base["latitude"].values)
    return drop_reposts(pd.concat([base.reset_index(drop=True), feats], axis=1))


def retrain(old_bundle, note="retrained with uploaded data", progress=None):
    """progress(step, text): optional callback so the app can show which step is running."""
    say = progress or (lambda step, text: None)
    say(1, "Joining listings with features")
    df_all = assemble_training_data()
    df, X, y, _ = prepare_training(df_all)
    groups = spatial_groups(df["x"], df["y"])
    say(2, f"Spatial block cross-validation ({C.N_FOLDS} folds, {len(df)} listings)")
    sp, oof = cross_validate(old_bundle["model_name"], old_bundle["params"], X, y, groups)
    reg = load_registry()
    new_v = max(e["version"] for e in reg["versions"]) + 1
    say(3, f"Training the final model v{new_v}")
    b = fit_bundle(df_all, old_bundle["model_name"], old_bundle["params"], sp, version=new_v, note=note,
                   extra={"comparison": old_bundle.get("comparison"),
                          "oof_pred": dict(zip(df["id"], oof))})
    save_bundle(b)
    say(4, f"Predicting every {C.GRID_RES_M} m grid cell and writing the value / price-index maps")
    run_value_mapping(b)
    return b


def _merge_located(df: pd.DataFrame) -> pd.DataFrame:
    """Fill empty latitude/longitude/collector from data/private/coords_*.csv (tools/locate_listings.py)."""
    files = sorted((C.DATA / "private").glob("coords_*.csv"))
    if not files:
        return df
    loc = (pd.concat([pd.read_csv(f, dtype=str) for f in files]).sort_values("saved_at")
           .drop_duplicates("ilan_no", keep="last").set_index("ilan_no"))
    loc = loc[loc["status"] != "skip"]
    key = df["ilan_no"].astype(str).str.strip()
    for c in ("latitude", "longitude", "collector"):
        if c not in df:
            df[c] = np.nan
        df[c] = df[c].fillna(key.map(loc[c]))
    approx = key.map(loc["status"]).eq("approx")
    if "notes" not in df:
        df["notes"] = np.nan
    df.loc[approx, "notes"] = df.loc[approx, "notes"].fillna("").str.cat(["approx location"] * approx.sum(),
                                                                          sep="; ").str.strip("; ")
    return df


def load_corrections() -> pd.DataFrame:
    """Manual corrections found when a listing page was checked again: data/private/corrections.csv
    (ilan_no, action = "remove" or "m2", value, reason). The entry workbooks themselves are not changed."""
    p = C.DATA / "private" / "corrections.csv"
    cols = ["ilan_no", "action", "value"]
    return pd.read_csv(p, dtype=str, encoding="utf-8-sig") if p.exists() else pd.DataFrame(columns=cols, dtype=str)


def correct_areas(df: pd.DataFrame, cor: pd.DataFrame) -> pd.DataFrame:
    """Replace wrongly typed areas and update the unit price."""
    fix = cor[cor["action"] == "m2"].set_index("ilan_no")["value"].astype(float)
    new = df["ilan_no"].astype(str).str.strip().map(fix)
    df = df.assign(m2=new.fillna(df["m2"]))
    return df.assign(unit_tl_m2=df["fiyat_tl"] / df["m2"])


def drop_buildings(df: pd.DataFrame, cor: pd.DataFrame) -> pd.DataFrame:
    """Remove the listings marked "remove": their price also pays for a building, so it is not a land price."""
    out = set(cor.loc[cor["action"] == "remove", "ilan_no"])
    return df[~df["ilan_no"].astype(str).str.strip().isin(out)].reset_index(drop=True)


def load_raw_listings() -> pd.DataFrame:
    """Private listings: data/private/listings.xlsx (entry workbook) if it has rows, else listings.csv.
    Rows of new_listings.xlsx (collected later) are added after them, so the older ids do not change."""
    xlsx = C.DATA / "private" / "listings.xlsx"
    if xlsx.exists():
        books = [p for p in (xlsx, xlsx.with_name("new_listings.xlsx")) if p.exists()]
        df = pd.concat([pd.read_excel(p, sheet_name="listings", dtype=str, skiprows=[1]) for p in books],  # row 2 = help
                       ignore_index=True)
        df = df.loc[:, ~df.columns.str.startswith("unit_tl_m2")]
        df = df.dropna(how="all", subset=[c for c in ("ilan_no", "latitude", "fiyat_tl") if c in df])
        if len(df):
            if "coords" in df:  # "39.791234, 32.804567" pasted from Google Maps
                ll = df["coords"].fillna("").str.extract(r"(-?\d+[.,]\d+)\s*[,;\s]\s*(-?\d+[.,]\d+)")
                ll = ll.apply(lambda col: col.str.replace(",", ".", regex=False))
                for i, c in enumerate(("latitude", "longitude")):
                    df[c] = df.get(c, pd.Series(index=df.index, dtype=str)).fillna(ll[i])
            df = _merge_located(df)
            for c in ("ilan_tarihi", "collection_date"):  # Excel dates -> YYYY-MM-DD
                if c in df:
                    df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d").fillna(df[c])
            return df
    return pd.read_csv(C.RAW_LISTINGS, dtype=str, encoding="utf-8-sig")
