"""Build the comprehensive project report from the pipeline outputs.

Writes (git-ignored folder report/output/):
  report_public.docx   without Appendix A -> may be published; its PDF is copied to report.pdf in the project root
  report_private.docx  with Appendix A (İlan No + URL of every listing) -> only for the course submission
PDFs are made when LibreOffice is installed. Text written in
report/sections/*.md (if present) is inserted to replace the default paragraphs.
Usage:  python report/build_report.py
"""
import json
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402
from src import model_utils as M  # noqa: E402

OUT = C.ROOT / "report" / "output"
OUT.mkdir(parents=True, exist_ok=True)
FIG = "../../outputs/figures/"


def section(name, default):
    p = C.ROOT / "report" / "sections" / f"{name}.md"
    return p.read_text(encoding="utf-8").strip() if p.exists() else default


def md_table(df, digits=3):
    return df.round(digits).to_markdown(index=False)


def cv_text(comp):
    """Compare random CV with spatial block CV, worded from the actual R² values."""
    diff = comp.set_index("Model")["Random-CV R²"] - comp.set_index("Model")["Spatial-CV R²"]
    r2 = comp.set_index("Model")[["Random-CV R²", "Spatial-CV R²"]]
    fmt = lambda names: " and ".join(
        f"{m} (R² {r2.loc[m].iloc[0]:.3f} vs {r2.loc[m].iloc[1]:.3f})" for m in names)
    higher, same, lower = diff[diff > 0.01].index, diff[diff.abs() <= 0.01].index, diff[diff < -0.01].index
    parts = []
    if len(higher):
        parts.append(f"Random CV gives higher scores than spatial CV for {fmt(higher)}, which is consistent with an "
                     "optimistic bias caused by spatial autocorrelation.")
    if len(same):
        parts.append(f"The two are practically equal for {fmt(same)}.")
    if len(lower):
        parts.append(f"Random CV gives lower scores for {fmt(lower)}.")
    return " ".join(parts + ["Spatial CV was used to select the model."])


def resid_text(resid, moran):
    if not resid:
        return ""
    q = resid["ratio_quantiles"]
    return (f"\n**Residual diagnostics.** The out-of-fold residuals of the best model (ln asking − ln predicted) have a "
            f"Global Moran's I of **{resid['morans_I']:.3f}** (pseudo p = {resid['p_value']:.3f}, {resid['weights']}), "
            f"compared with I = {moran['morans_I']:.3f} for the prices themselves: the spatial features explain the "
            f"spatial structure of land value and no significant autocorrelation is left in the errors. "
            f"**Uncertainty.** For half of the listings the asking price lies between {q['0.25']:.2f} and {q['0.75']:.2f} "
            f"times the prediction (80 %: {q['0.1']:.2f}–{q['0.9']:.2f}); {resid['share_within_15pct']:.0%} are within ±15 % "
            f"and {resid['share_within_30pct']:.0%} within ±30 %. Asking prices of individual parcels therefore vary much more "
            f"than the location value, which is typical for asking-price data (negotiation margin, hisseli shares, "
            f"unobserved parcel quality). The application shows this range next to every prediction, and "
            f"{resid['n_check_data']} listings whose asking price is below ⅓ or above 3× the prediction are labelled "
            f"\"Check data\" instead of \"underpriced/overpriced\".")


def location_stats():
    """How the listing coordinates were obtained (from the private entry workbook + locate-tool files). The counts are
    stored in data/processed/location_stats.json, so the report can also be built without the private files."""
    store = C.PROCESSED / "location_stats.json"
    try:
        raw = M.load_raw_listings()
    except Exception:
        return location_text(**json.loads(store.read_text()))
    lat = pd.to_numeric(raw.get("latitude"), errors="coerce")
    located = int(lat.notna().sum())
    approx = int(raw.get("notes", pd.Series(dtype=str)).fillna("").str.contains("approx").sum())
    ada = int((raw.get("ada").notna() & lat.notna()).sum()) if "ada" in raw else 0
    counts = {"located": located, "approx": approx, "ada": ada, "dropped": len(raw) - located,
              "buildings": int((M.load_corrections()["action"] == "remove").sum())}
    store.write_text(json.dumps(counts, indent=2))
    return location_text(**counts)


def location_text(located, approx, ada, dropped, buildings=0):
    text = (f"Each parcel was located **manually** on a satellite map (tools/locate_listings.py, which only stores the "
            f"user's clicks): for the {ada} listings that state Ada/Parsel the parcel was looked up in TKGM Parsel "
            f"Sorgu, otherwise the position was taken from the listing's location map. {located - approx} locations are "
            f"exact; {approx} are approximate (only an area circle shown, or the mahalle centre for listings without a "
            f"map) and {dropped} listings that could not be located were excluded.")
    return {"text": text, "approx": approx, "located": located, "buildings": buildings}


def robust_text(rob, cv):
    """Stricter accuracy tests of step 5b."""
    if not rob:
        return ""
    n, base = rob["nested"], rob["baseline_nearest_listings"]
    rows = [("Same folds for tuning and testing (Table 4)", cv["R2"], cv["RMSE"]),
            ("Nested CV: tuning kept separate from testing", n["R2"], n["RMSE"])]
    rows += [(f"{k} blocks, mean of 10 random fold splits (R² {v['R2_min']:.2f} to {v['R2_max']:.2f})", v["R2_mean"],
              v["RMSE_mean"]) for k, v in rob["blocks"].items()]
    rows += [("Baseline: distance-weighted mean of the 8 nearest listings", base["R2"], base["RMSE"])]
    t = pd.DataFrame(rows, columns=["Test", "R²", "RMSE (TL/m²)"])
    t["R²"], t["RMSE (TL/m²)"] = t["R²"].map("{:.2f}".format), t["RMSE (TL/m²)"].map("{:,.0f}".format)
    far, near = rob["blocks"]["10 km"], sorted((n["R2"], rob["blocks"]["2 km"]["R2_mean"]))
    gain = n["R2"] - base["R2"]
    versus = ("clearly better than" if gain >= 0.05 else "only slightly better than" if gain >= 0.015
              else "about the same as" if gain > -0.015 else "lower than")
    return f"""
**How reliable is this score?** The scores in Table 4 are somewhat optimistic, because the folds that were used to choose
the model and its settings were also used to test it. Table 5 therefore adds stricter tests. In the nested
cross-validation the model type and the settings are chosen again inside every training part, so the test blocks have no
influence on the choice. Larger blocks show what happens when the nearest known listings are farther away.

{t.to_markdown(index=False, disable_numparse=True)}

*Table 5. Stricter accuracy tests.*

The realistic accuracy is R² ≈ {near[0]:.2f}–{near[1]:.2f} close to known listings and R² ≈ {far['R2_mean']:.2f} several kilometres away
from them. On the same test folds the nested score (R² = {n['R2']:.2f}) is {versus} the simple baseline, which only averages the 8
nearest listings and keeps farmland apart from other land (R² = {base['R2']:.2f}); location and this zoning split alone therefore
already give most of the accuracy. Map areas more than {C.LOW_CONF_DIST_M / 1000:.0f} km from every listing are drawn faded, because accuracy falls with distance.
"""


def coverage_text():
    """Share of the district that the feature layers cover."""
    d = F.district()
    if d is None:
        return ""
    share = d.intersection(gpd.GeoSeries([box(*C.BBOX)], crs=4326).to_crs(C.CRS_PROJECTED).iloc[0]).area / d.area
    return (f"The feature layers cover {share:.0%} of the district area; the rest, mainly the southern end, lies outside the bounding box "
            "and is not valued.")


def build_md(private=True):
    b = M.load_bundle()
    reg = M.load_registry()
    pts = pd.read_csv(C.PROCESSED / "value_points.csv")
    moran = json.loads((C.OUTPUTS / "morans_i.json").read_text())
    comp = pd.read_csv(C.OUTPUTS / "model_comparison.csv")
    tun = pd.read_csv(C.OUTPUTS / "tuning_results.csv")
    shap_imp = pd.read_csv(C.OUTPUTS / "shap_importance.csv", index_col=0)["mean_abs_shap"]
    s2_date = (C.LAYERS / "s2_date.txt").read_text() if (C.LAYERS / "s2_date.txt").exists() else "n/a"
    osm_meta = json.loads((C.LAYERS / "osm_metadata.json").read_text()) if (C.LAYERS / "osm_metadata.json").exists() else {}
    cv = b["metrics_spatial_cv"]
    loc = location_stats()
    rp = C.OUTPUTS / "residual_diagnostics.json"
    resid = json.loads(rp.read_text()) if rp.exists() else None
    rob_p = C.OUTPUTS / "robustness.json"
    rob = json.loads(rob_p.read_text()) if rob_p.exists() else None
    n_repost = loc["located"] - loc["buildings"] - len(pts)
    reg_d = pd.read_csv(C.PROCESSED / "regression_dataset.csv")
    n_emsal, n_gabari = int(reg_d["emsal"].notna().sum()), int(reg_d["gabari"].notna().sum())
    n_tapu = int((reg_d["tapu_durumu"] == "Belirtilmemiş").sum())
    by_imar = (pts.groupby("imar_durumu")["unit_tl_m2"].agg(["count", "median", "mean", "min", "max"])
               .sort_values("count", ascending=False).reset_index())
    by_imar.columns = ["İmar durumu", "n", "Median TL/m²", "Mean TL/m²", "Min", "Max"]
    dates = pd.to_datetime(pts["ilan_tarihi"], errors="coerce")
    top = ", ".join(f"`{k}`" for k in shap_imp.index[:6])
    tun_t = (tun.sort_values("spatial_RMSE").groupby("model").head(3)
             .sort_values(["model", "spatial_RMSE"])[["model", "trial", "params", "spatial_R2", "spatial_RMSE"]].copy())
    tun_t["params"] = tun_t["params"].astype(str).str.replace("'", "").str.slice(0, 95)
    per = f"{C.LISTING_COLLECTION_PERIOD[0]} → {C.LISTING_COLLECTION_PERIOD[1]}"
    feat_t = pd.DataFrame([(k, *v) for k, v in F.FEATURE_DOCS.items()],
                          columns=["Feature", "Unit", "Source / processing", "Date", "Resolution"])
    ad_t = pd.DataFrame([(f, u, "listing (manual)", per, "point") for f, u in
                         [("imar_durumu (one-hot)", "category"), ("emsal", "ratio"), ("gabari", "m"), ("log_area", "ln m²"),
                          ("tapu_durumu (one-hot)", "category"), ("kimden (one-hot)", "category")]],
                        columns=feat_t.columns)
    demo = "\n\n> **WARNING: this report was generated from SYNTHETIC DEMO DATA.**\n" if C.DEMO_FLAG.exists() else ""
    students = "\n".join(f"| {n} | {no} |" for n, no in C.STUDENTS)

    md = f"""# {C.PROJECT_TITLE}

**{C.COURSE}** — Department of Computer Engineering

| Group member | Student number |
|---|---|
{students}

**Supervisor: {C.SUPERVISOR}**

GitHub: {C.GITHUB_URL}  ·  Zenodo DOI: https://doi.org/{C.ZENODO_DOI}  ·  Hosted system: {C.HOSTED_URL}

Date: {date.today():%d %B %Y}{demo}

<<<PAGEBREAK>>>

## Abstract

{section("abstract", f"This project develops a GIS and machine-learning based land valuation system for {C.STUDY_AREA_NAME}. "
f"{loc['located']} 'Satılık Arsa' listings were collected manually between {C.LISTING_COLLECTION_PERIOD[0]} and "
f"{C.LISTING_COLLECTION_PERIOD[1]}, geolocated and enriched with {len(b['features'])} model inputs derived from "
f"the listing details, Google Earth Engine remote-sensing layers and OpenStreetMap accessibility layers. "
f"Land value is spatially clustered (Global Moran's I = {moran['morans_I']:.3f}, p = {moran['p_value']:.3f}). "
f"Random Forest, XGBoost and LightGBM were tuned and compared with spatial block cross-validation; the best model, "
f"{b['model_name']}, reached R² = {cv['R2']:.3f} and RMSE = {cv['RMSE']:,.0f} TL/m²"
+ (f" (R² = {rob['nested']['R2']:.2f} in a stricter nested test, and {rob['blocks']['10 km']['R2_mean']:.2f} far from known listings)" if rob else "")
+ f". The model was used to map land value on a "
f"{C.GRID_RES_M} m grid and a price index (median = 100), and is served in a standalone web GIS decision support system for "
f"fair-price checks, best-value search, scenario analysis, data upload and retraining.")}

## 1. Introduction and objectives

{section("introduction", "Land value information is needed by buyers (is the asking price fair?), appraisers, municipalities "
"(taxation, expropriation) and planners. Official valuation data are rarely public in Türkiye, while online listings give "
"a dense, up-to-date - although asking-price based - picture of the market. The objectives were to (1) build a geolocated "
"listing database, (2) derive value-related spatial features, (3) compare tree-based machine-learning models with "
"spatially honest validation, (4) map land value over the district and (5) deliver the results through an "
"open-source, hosted web GIS decision support system.")}

## 2. Study area and data collection

**Study area:** {C.STUDY_AREA_NAME} (bounding box lon {C.BBOX[0]}–{C.BBOX[2]}, lat {C.BBOX[1]}–{C.BBOX[3]}; projected CRS {C.CRS_PROJECTED}).
{coverage_text()}
Figure 1 shows a recent Sentinel-2 L2A true-colour image of the study area visualised in Google Earth Engine; **image date: {s2_date}**.

![Figure 1. Study area – Sentinel-2 RGB]({FIG}study_area_sentinel2.png)

**Listings.** {loc['located']} 'Satılık Arsa' listings were collected **manually** from publicly visible real-estate listings on **{C.LISTING_SOURCE}**
between **{C.LISTING_COLLECTION_PERIOD[0]} and {C.LISTING_COLLECTION_PERIOD[1]}** (listing dates {dates.min():%d.%m.%Y} – {dates.max():%d.%m.%Y}).
No scraping tools or bots were used and the terms of use of the websites were followed. Seller names and phone numbers were
not recorded. For each listing the İlan No, İlan Tarihi, URL, İmar Durumu, m², Fiyat (TL), Kaks (Emsal), Gabari, Tapu Durumu
and Kimden were recorded. {loc['text']} The URL and
İlan No are kept as references in the private Appendix A only; the public repository contains an anonymous id.
{n_repost} adverts repeated a parcel that was already in the data (same price and area within {C.REPOST_DIST_M} m) and were
removed. The pages of listings whose title mentions a building were checked by hand, and {loc['buildings']} listings whose price also
pays for a building or a foundation were removed, which leaves **{len(pts)} land parcels**.

**Completeness.** All listings have İmar Durumu, m², Fiyat and Kimden; Tapu Durumu was not stated in {n_tapu} listings (class "Belirtilmemiş"). Kaks (Emsal) was stated in only
{n_emsal} and Gabari in {n_gabari} of {len(pts)} listings, because the listing site rarely shows them for land. Missing values
were filled with the median during modelling, so these two variables carry almost no information (SHAP ≈ 0); this is
reported as a data limitation and the emsal scenario of the application explains it to the user.

**Label.** unit_tl_m2 = Fiyat / m². Values outside the 1st–99th percentile of the collected listings
({M.label_bounds()[0]:,.0f}–{M.label_bounds()[1]:,.0f} TL/m²) were removed as likely typing errors / outliers before modelling.
The same fixed limits are used when the model is retrained with uploaded listings (uploads outside them are rejected
with a message), so new data can never push original listings out of the training set.

{md_table(by_imar, 0)}

*Table 1. Unit price (TL/m²) by zoning status.*

## 3. Feature preparation

**Choice of features (prior research).** The features follow the hedonic pricing approach, in which the price of land
is explained by its own characteristics and its location (Rosen, 1974). Zoning (imar durumu), building rights (emsal,
gabari), parcel area and title-deed type are the legal and physical characteristics used in Turkish mass-appraisal
studies (Yilmazer & Kocaman, 2020). Distance to the centre reflects the bid-rent theory of land value (Alonso, 1964);
distances to roads, public transport, schools and hospitals measure accessibility to services, and proximity to parks
and water measures environmental amenities that raise property prices (Luttik, 2000). Night-time lights (VIIRS) are a
proxy for economic activity and urbanisation (Henderson et al., 2012), and NDVI, NDBI, MNDWI, built-up share and
built-up change describe vegetation, development pressure and land cover, as in machine-learning valuation models
that combine remote sensing with listing data (Kok et al., 2017; Yilmazer & Kocaman, 2020).

{len(b['features'])} model inputs were prepared ({len(C.STACK_BANDS)} spatial features + listing attributes). Remote-sensing
features are the mean within {C.FOCAL_RADIUS_M} m around each location; accessibility features are Euclidean distances
computed from OpenStreetMap layers (downloaded with a margin of {min(C.OSM_MARGIN_DEG.values())}–{max(C.OSM_MARGIN_DEG.values())}° around the study area, so that
the nearest facility is found even when it lies in a neighbouring district) downloaded on {osm_meta.get('download_date', 'n/a')}
({', '.join(f'{k}: {v}' for k, v in osm_meta.get('layers', {}).items())} features). All layers are aligned on a
{C.GRID_RES_M} m grid and stored in the backend as one GeoTIFF (feature_stack.tif), so the features can be computed
locally for any location.

{feat_t.to_markdown(index=False)}
{ad_t.to_markdown(index=False).split(chr(10), 2)[2]}

*Table 2. Features, sources, dates and resolution.*

## 4. Spatial regression dataset and spatial autocorrelation

All features were joined to the listing points (one row = one listing) and saved as value_points.gpkg / .shp / .geojson,
value_points.csv, regression_dataset.csv (id, latitude, longitude, x, y, unit_tl_m2 and all features) and
data_dictionary.md.

Global Moran's I of ln(unit_tl_m2) with {moran['weights']} weights is **I = {moran['morans_I']:.3f}**
(E[I] = {moran['expected_I']:.3f}, z = {moran['z_score']:.2f}, pseudo p = {moran['p_value']:.3f}, 999 permutations),
i.e. land values are significantly spatially clustered. LISA clusters: {', '.join(f'{k}: {v}' for k, v in moran['lisa_counts'].items())}.
This autocorrelation is the reason why ordinary random cross-validation would over-estimate accuracy and spatial block
cross-validation was used.

![Figure 2. Global Moran's I and LISA cluster map]({FIG}morans_lisa.png)

## 5. Model development, tuning and evaluation

Target: ln(unit_tl_m2) (skewed price distribution); metrics are computed after back-transformation in TL/m².
Validation: **spatial block cross-validation** – the study area was divided into {C.BLOCK_SIZE_M / 1000:.0f} km × {C.BLOCK_SIZE_M / 1000:.0f} km
blocks and GroupKFold (k = {C.N_FOLDS}) keeps every block entirely in either the training or the test fold (Figure 3).
Hyper-parameters were tuned by **randomized search**: for every model the library defaults (trial 1) and
{C.TUNING_ITER} random configurations from a predefined search space were each evaluated with the same spatial block CV
({len(tun)} trainings × {C.N_FOLDS} folds in total, Figure 4). Table 3 lists the three best configurations of each model;
the tuned models are compared in Table 4 together with their default-parameter baseline and a random (non-spatial) CV.

![Figure 3. Spatial CV blocks]({FIG}cv_blocks.png)

![Figure 4. Hyper-parameter tuning]({FIG}tuning.png)

{md_table(tun_t, 3)}

*Table 3. Best three hyper-parameter configurations per model (spatial block CV).*

{md_table(comp, 3)}

*Table 4. Model comparison (best trial of each model).*

The best model is **{b['model_name']}** (spatial-CV R² = {cv['R2']:.3f}, RMSE = {cv['RMSE']:,.0f} TL/m²,
MAE = {cv['MAE']:,.0f} TL/m², MAPE = {cv['MAPE_%']:.1f} %). {cv_text(comp)}
{robust_text(rob, cv)}
{resid_text(resid, moran)}

![Figure 5. Observed vs predicted (spatial out-of-fold)]({FIG}obs_vs_pred.png)

**Explainability (SHAP).** The most influential features are {top} (Figure 6). {section("shap", "Distance "
"features should be read as indicators of location rather than as causes: hospitals, clinics and schools stand in "
"built-up towns, so distance to them mainly measures how close a parcel is to a town, "
"which buyers value. Agricultural zoning (Tarla) and large parcel areas lower the unit price, as expected.")}

![Figure 6. SHAP summary]({FIG}shap_summary.png)

![Figure 7. SHAP dependence of the top features]({FIG}shap_dependence.png)

## 6. Land value mapping

The best model predicts TL/m² for every {C.GRID_RES_M} m grid cell for a reference parcel
({b['reference']['imar_durumu']}, {b['reference']['m2']:.0f} m², emsal {b['reference']['emsal']:.2f}); the price index
is prediction / study-area median × 100 (Figure 8). Outputs: value_map_tl_m2.tif, price_index.tif.
The maps are clipped to the {C.DISTRICT_NAME} district boundary (OpenStreetMap) within the bounding box, and water cells
(ESA WorldCover class {C.WATER_CLASS}) are not valued; the median is taken over the remaining cells.
Areas more than {C.LOW_CONF_DIST_M / 1000:.0f} km from every listing are faded, because the model has no nearby prices there.
Because one reference parcel cannot represent every zoning type, Figure 9 repeats the prediction for the three most
common zoning classes at the same locations: farmland (Tarla) is valued clearly lower than Villa and Konut land, while
the spatial pattern (highest around the town and the lake, lowest in the rural south) is the same. In the application the
map can be shown for any imar durumu.

![Figure 8. Land value map and price index]({FIG}value_map.png)

![Figure 9. Predicted land value by zoning status]({FIG}value_map_by_imar.png)

## 7. Decision support system design and implementation

{section("dss", f"""The web GIS application is built with **Streamlit + Folium (Leaflet)** and runs entirely on the group's
own Python backend: the trained model, the listing data and all feature layers (feature_stack.tif, OSM GeoPackage, local
Sentinel-2 basemap) are stored in the repository, and upload, retraining, prediction and map generation are executed
locally. No Google Earth Engine, Google Maps or other external data API is called at run time; the online street
(OpenStreetMap) and satellite (Esri) tiles are display-only backgrounds, and the local Sentinel-2 image or a blank background
can be selected for fully offline use.
The analysis and the official GeoTIFF outputs use the {C.GRID_RES_M} m grid; for speed (and the 1 GB memory of the free
hosting) the interactive map displays a {C.APP_GRID_RES_M} m aggregation of the same grid, while every clicked location
and listing is still valued from the {C.GRID_RES_M} m features. The feature stack is stored as scaled integers
(e.g. NDVI × 1000, distances in m), which keeps it small enough for the repository without losing meaningful precision.

| Function | Implementation |
|---|---|
| Value at any location | click the map → features sampled from feature_stack.tif → model prediction (TL/m² + index) |
| Listing details | listing points with popups: asking price, predicted value, ratio, class |
| Fair-price check | select listing or enter location/m²/imar/asking price → underpriced / fair / overpriced (fair = middle {C.FAIR_COVERAGE:.0%} of asking ÷ out-of-fold prediction, adjustable), with the typical price range of the model; ratios below ⅓ or above 3 are labelled "Check data" |
| Best-value search | budget, area range and imar filter → listings ranked by asking ÷ predicted, numbered on the map |
| Filter & visualise | by imar durumu (listings and predicted surface) and value class / index class |
| Scenarios | rezoning (e.g. Tarla → Konut), change emsal, or add a metro/bus station, park, school, hospital, road at a clicked location → % change map. The app states that the facility scenario is exploratory and not a forecast: the model learned where facilities are, not what building one does to prices |
| Price index map | grid index, study-area median = 100, with legend |
| Upload | listings and feature data as CSV / GeoJSON following templates; column, number and coordinate validation with row-level messages |
| Protection | on a public server, adding data and retraining need the team password, because they change the model for all visitors |
| Model update | retrain with uploaded data, re-predict, regenerate maps; accuracy before/after with model version and date |
| Download | listing valuations CSV, value map and price index GeoTIFF, grid CSV |

Every page shows the project title, all group members, the supervisor and the disclaimer that the results are guidance
only and not an official appraisal by a licensed valuation expert. Current model: {b['model_name']} v{b['version']}
({b['trained_at']}); {len(reg['versions'])} version(s) in the registry.""")}

{app_screens()}

## 8. Findings, limitations and future work

{section("findings", f"""* Land value in {C.STUDY_AREA_NAME} is strongly spatially structured (Moran's I = {moran['morans_I']:.3f}).
* {b['model_name']} gave the lowest spatial-CV error; the most important drivers were {top}.
* The model explains the spatial pattern: the residuals are not spatially autocorrelated{(f" (Moran's I = {resid['morans_I']:.3f})" if resid else "")}.
* Individual asking prices vary strongly around the prediction (typical error ±{cv['MAPE_%']:.0f} %), so a fair-price label
  is a screening signal, not a verdict; the application therefore shows the typical price range next to every label.
* Limitations: asking prices are not transaction prices; {loc['approx']} of {loc['located']} listing locations are approximate
  (mahalle-level or area-only); 
  scenario results compare existing parcels and do not prove cause and effect; accuracy falls with distance from known
  listings (Table 5); emsal and gabari were rarely stated, so their effect could not be learned; the number of listings ({len(pts)}) limits
  the model for rare zoning classes; the value map assumes a reference parcel (Figure 9 shows the zoning effect).
* Future work: add transaction data (TKGM), listings with emsal/gabari from municipal zoning plans, mahalle-level indices,
  temporal updating with inflation-adjusted prices (the fixed TL/m² plausibility limits must then be updated)
  and model-based prediction intervals (e.g. quantile regression).""")}

## 9. Links

* GitHub repository: {C.GITHUB_URL}
* Zenodo DOI: https://doi.org/{C.ZENODO_DOI}
* Hosted web GIS application: {C.HOSTED_URL}

## References

* Copernicus Sentinel-2 L2A (ESA), via Google Earth Engine `COPERNICUS/S2_SR_HARMONIZED`.
* Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200.
* Pesaresi, M., Politis, P. (2023). GHS-BUILT-S R2023A, European Commission JRC.
* Elvidge, C. et al. (2017). VIIRS night-time lights. Int. J. Remote Sensing 38(21).
* Farr, T. G. et al. (2007). The Shuttle Radar Topography Mission. Rev. Geophys. 45.
* OpenStreetMap contributors (ODbL), downloaded via the Overpass API.
* Esri World Imagery (app background tiles only, not used as model input), © Esri and its data providers.
* Alonso, W. (1964). Location and Land Use: Toward a General Theory of Land Rent. Harvard University Press.
* Henderson, J. V., Storeygard, A., Weil, D. N. (2012). Measuring economic growth from outer space. American Economic Review 102(2), 994–1028.
* Kok, N., Koponen, E.-L., Martínez-Barbosa, C. A. (2017). Big data in real estate? From manual appraisal to automated valuation. Journal of Portfolio Management 43(6), 202–211.
* Luttik, J. (2000). The value of trees, water and open space as reflected by house prices in the Netherlands. Landscape and Urban Planning 48(3–4), 161–167.
* Rosen, S. (1974). Hedonic prices and implicit markets: product differentiation in pure competition. Journal of Political Economy 82(1), 34–55.
* Yilmazer, S., Kocaman, S. (2020). A mass appraisal assessment study using machine learning based on multiple regression and random forest. Land Use Policy 99, 104889.
* Breiman, L. (2001). Random Forests. Machine Learning 45, 5–32.
* Chen, T., Guestrin, C. (2016). XGBoost. KDD '16.
* Ke, G. et al. (2017). LightGBM. NeurIPS 30.
* Lundberg, S., Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). NeurIPS 30.
* Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical structure. Ecography 40.
* Anselin, L. (1995). Local indicators of spatial association – LISA. Geographical Analysis 27(2).

{APPENDIX + private_appendix() if private else "Appendix A (listing references) is part of the private course submission only."}
"""
    return md


APPENDIX = """<<<PAGEBREAK>>>

## Appendix A – Listing references (PRIVATE – not published on GitHub)

"""


def app_screens():
    caps = {"app_1_map": "Value & price-index map with click valuation", "app_2_fair_price": "Fair-price check",
            "app_3_best_value": "Best-value search", "app_4_scenarios": "Scenario analysis",
            "app_5_upload": "Upload, validation and retraining", "app_retrain_before_after": "Retraining demonstration: price index without vs. with the 30 most recently posted listings added as an upload (tools/retrain_figure.py)",
            "app_6_download": "Download of valuation results", "app_7_model": "Model & methods page"}
    out, n = [], 10
    for stem, cap in caps.items():
        if (C.FIGURES / f"{stem}.png").exists():
            out.append(f"![Figure {n}. Web GIS application – {cap}]({FIG}{stem}.png)")
            n += 1
    return "\n\n".join(out) or "*Insert screenshots of each tab here.*"


def private_appendix():
    p = C.DATA / "private" / "value_points_private.csv"
    if not p.exists():
        return "_Private listing file not found._"
    d = pd.read_csv(p)[["id", "ilan_no", "ilan_tarihi", "url"]]
    return d.to_markdown(index=False)


# ------------------------------------------------------------------ minimal markdown -> docx
def join_wrapped_lines(md: str) -> list[str]:
    """Join source lines that belong to one paragraph or bullet (two trailing spaces keep a line break)."""
    out, open_par = [], False
    for ln in md.split("\n"):
        own_line = not ln.strip() or ln.startswith(("#", "|", "![", "<<<"))
        new_par = ln.startswith(("* ", "- ", "> "))
        if open_par and not own_line and not new_par:
            out[-1] = out[-1].rstrip() + " " + ln.strip()
        else:
            out.append(ln.rstrip())
        open_par = not own_line and not ln.endswith("  ")
    return out


def md_to_docx(md: str, path: Path):
    doc = Document()
    props = doc.core_properties
    props.author = ", ".join(n for n, _ in C.STUDENTS)
    props.title = next(ln[2:] for ln in md.split("\n") if ln.startswith("# "))
    props.comments = ""
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)
    lines = join_wrapped_lines(md)
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == "<<<PAGEBREAK>>>":
            doc.add_page_break()
        elif ln.startswith("# "):
            h = doc.add_heading(ln[2:], 0); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif ln.startswith("## "):
            doc.add_heading(ln[3:], 1)
        elif ln.startswith("!["):
            m = re.match(r"!\[(.*)\]\((.*)\)", ln)
            img = (OUT / m.group(2)).resolve()
            if img.exists():
                doc.add_picture(str(img), width=Cm(16))
                cap = doc.add_paragraph(m.group(1)); cap.runs[0].italic = True
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s:\-|]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c, val in enumerate(row[:len(rows[0])]):
                    cell = t.cell(r, c); cell.text = val.replace("**", "").replace("`", "")
                    for p in cell.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(8); run.bold = r == 0
            continue
        elif ln.startswith(("* ", "- ")):
            add_rich(doc.add_paragraph(style="List Bullet"), ln[2:])
        elif ln.startswith("> "):
            add_rich(doc.add_paragraph(), ln[2:])
        elif ln.strip():
            add_rich(doc.add_paragraph(), ln)
        i += 1
    doc.save(path)


def add_rich(p, text):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and len(part) > 1:
            p.add_run(part[1:-1]).italic = True
        elif part.startswith("`"):
            p.add_run(part[1:-1]).font.name = "Consolas"
        else:
            p.add_run(part)


def to_pdf(docx: Path) -> Path | None:
    exe = shutil.which("soffice") or next((p for p in (r"C:\Program Files\LibreOffice\program\soffice.exe",
                                                       "/Applications/LibreOffice.app/Contents/MacOS/soffice")
                                           if Path(p).exists()), None)
    if not exe:
        print("LibreOffice not found: export the .docx to PDF by hand")
        return None
    subprocess.run([exe, "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)], check=True,
                   stdout=subprocess.DEVNULL, timeout=300)
    return docx.with_suffix(".pdf")


def main():
    has_private = (C.DATA / "private" / "value_points_private.csv").exists()
    for name, private in [("report_public", False)] + ([("report_private", True)] if has_private else []):
        md = build_md(private)
        (OUT / f"{name}.md").write_text(md, encoding="utf-8")
        md_to_docx(md, OUT / f"{name}.docx")
        pdf = to_pdf(OUT / f"{name}.docx")
        if pdf and not private:
            shutil.copy(pdf, C.ROOT / "report.pdf")
        print("report written:", pdf or OUT / f"{name}.docx")
    if not has_private:
        print("data/private not found: only the public report was built (no Appendix A)")


if __name__ == "__main__":
    main()
