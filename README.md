# A GIS and ML-Based Land Parcel Valuation System for Decision Support

<!--BADGES-->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25130859.svg)](https://doi.org/10.5281/zenodo.25130859)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://golbasi-land-valuation.streamlit.app)
<!--/BADGES-->

**Course:** CME434 Geographic Information Systems, Karabük University – Department of Computer Engineering
**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

<!--TEAM-->
| Group member | Student number |
|---|---|
| Mahmoud Mohammad | 2210213588 |
| Mohamad Moamen Attia | 2210213604 |
| Moamen Mohamad | 2210213584 |
<!--/TEAM-->

<!--LINKS-->
🌐 **Hosted system:** https://golbasi-land-valuation.streamlit.app  
📦 **Zenodo archive:** https://doi.org/10.5281/zenodo.25130859  
💻 **GitHub:** https://github.com/wd52963/land-parcel-valuation
<!--/LINKS-->

<!--AREA-->Study area: **Gölbaşı, Ankara (Türkiye)**.<!--/AREA--> This system estimates land value (TL/m² and a price index with the study-area median = 100) from manually collected "Satılık Arsa" listings. It combines the listing details, Google Earth Engine remote-sensing features and OpenStreetMap accessibility features, and compares Random Forest, XGBoost and LightGBM with spatial block cross-validation. The results are published as a standalone web GIS decision support system.

> ⚠️ The results are guidance only. They are **not an official appraisal** by a licensed valuation expert.

---

## Repository structure

```
config.py                     ← team names, study area, all settings (single source of truth)
run_pipeline.py               ← runs steps 1-6 + report
gee/export_features.js        ← Google Earth Engine script (Sentinel-2 RGB + 9 feature rasters)
src/
  step1_osm_layers.py         ← OSM layers (roads, transport, schools, hospitals, parks, water) → GeoPackage
  step2_build_stack.py        ← aligned 30 m feature stack (focal means + distance rasters) + S2 figure
  step3_build_dataset.py      ← value_points (csv/geojson/gpkg/shp), regression_dataset.csv, data_dictionary.md
  step4_spatial_autocorrelation.py ← Global Moran's I + LISA map
  step5_train_models.py       ← RF / XGBoost / LightGBM, tuning, spatial block CV, SHAP, comparison table
  step5b_robustness.py        ← stricter accuracy tests: nested CV, 5 / 10 km blocks, simple baseline
  step6_value_map.py          ← 30 m value map + price index GeoTIFFs
  features.py, model_utils.py ← shared feature engine + modelling code (also used by the app)
  make_demo_data.py           ← SYNTHETIC test data (only to try the pipeline)
app/streamlit_app.py          ← web GIS decision support system
notebooks/pipeline.ipynb      ← the whole workflow as a notebook
report.pdf                    ← public report (without the private listing appendix)
report/build_report.py        ← generates the reports: public, and private with Appendix A (git-ignored)
tests/                        ← fast checks of the core rules
tools/locate_listings.py      ← click-to-locate helper for MANUAL coordinate entry (data preparation only)
tools/retrain_figure.py       ← before/after retraining figure for the report
tools/screenshot_app.py       ← browser test + report screenshots of every app tab
data/layers/                  ← backend layers: feature_stack.tif (16 bands, 30 m), OSM GeoPackage, Sentinel-2 basemap
                                 (raw GEE downloads are git-ignored - re-create them with gee/export_features.js)
data/processed/               ← public dataset (NO URLs / İlan No) + data_dictionary.md
models/                       ← versioned models + registry.json
outputs/                      ← maps, tables, figures
```

## Reproduce

```bash
pip install -r requirements.txt
# 1. GEE: run gee/export_features.js in code.earthengine.google.com, download
#    gee_features.tif and S2_RGB_<date>.tif from Google Drive into data/layers/
# 2. enter the manually collected listings in data/private/listings.xlsx (python src/make_entry_workbook.py)
#    and locate each parcel with:  streamlit run tools/locate_listings.py
#    listings collected later go in data/private/new_listings.xlsx; listings to remove or areas to correct
#    after checking their pages go in data/private/corrections.csv (ilan_no, action = remove or m2, value)
python run_pipeline.py          # steps 1-6 + report
streamlit run app/streamlit_app.py --server.address localhost
python -m unittest discover tests
```

Try everything with synthetic data first: `python run_pipeline.py --demo`.

## Data

* **Listings:** 314 "Satılık Arsa" listings in Gölbaşı collected **manually** from publicly visible listing pages on emlakjet.com between 8 and 29 December 2026 (listing dates 30.09.2026 – 26.12.2026). Parcels were located by hand on a satellite map (TKGM Parsel Sorgu where Ada/Parsel was given); 305 locations are exact and 9 approximate. Three adverts repeated a parcel already in the data and 9 listings whose price also pays for a building or a foundation were removed after checking their pages by hand, which leaves 302 land parcels. No bots or scraping were used, and no seller names or phone numbers were recorded. Following the course rules, the public files contain only the variables the model needs: an anonymous id, coordinates, price, m², imar, date, emsal, gabari, tapu and kimden. **URLs and İlan No are kept only in the private report appendix** (`data/private/` is git-ignored).
* **Remote sensing (GEE):** Sentinel-2 SR (NDVI, NDBI, MNDWI), VIIRS night lights, SRTM elevation and slope, ESA WorldCover 2021, and GHSL built-up change 2000–2020.
* **Accessibility (OSM):** distances to the centre, main roads, public transport, schools, hospitals, parks and water.
* See [data/processed/data_dictionary.md](data/processed/data_dictionary.md) for the unit, source and resolution of every column.

## Results (spatial block cross-validation)

| Model | Spatial-CV R² | RMSE (TL/m²) | MAE (TL/m²) |
|---|---|---|---|
| **LightGBM** (best) | **0.686** | **4,585** | 2,067 |
| XGBoost | 0.684 | 4,600 | 1,949 |
| Random Forest | 0.610 | 5,107 | 2,166 |

These scores are slightly optimistic, because the same folds were used to choose the model settings. Stricter tests ([outputs/robustness.json](outputs/robustness.json)) give R² 0.66–0.68 close to known listings and 0.49 far from them (10 km blocks). A simple mean of the 8 nearest listings reaches 0.62 on the same folds as the nested test (0.66), so location and the farmland / other land split alone already give most of the accuracy. The typical error for a single parcel is about ±50%.

Land value is strongly clustered (Global Moran's I = 0.695, p = 0.001). Details: [outputs/model_comparison.md](outputs/model_comparison.md) and [outputs/figures/](outputs/figures).

## Web GIS decision support system

The app has these tabs: value and price-index map (click any location to see its value), fair-price check (fair = the middle 50% of asking ÷ predicted ratios, so only prices outside the model's typical error are called underpriced or overpriced), best-value search, scenarios (change emsal, or add a station, park, school, hospital or road; exploratory, not a forecast), upload and validation of new listings and feature data, retraining with before/after accuracy and model versions, and downloads.

**Standalone backend:** the model, the data and all feature layers are stored in this repository. Feature computation, upload, retraining, prediction and map generation run locally, and no GEE, Google Maps or other external API is called at run time. The map background is display-only: online street (OpenStreetMap) or satellite (Esri) tiles by default, or the local Sentinel-2 image (22 Oct 2026) / no background for fully offline use. The interactive map shows a 90 m aggregation of the 30 m grid for speed; clicked locations and listings are always valued from the 30 m features. The maps are clipped to the Gölbaşı district boundary (`data/layers/district.geojson`, OpenStreetMap), and water is not valued. Areas more than 2 km from every listing are faded (low confidence).

**Public server:** adding data and retraining change the model for every visitor, so they are locked until a password is set as `ADMIN_PASSWORD` in the Streamlit secrets (or as an environment variable). Everything else stays open. When the app is started with `--server.address localhost`, no password is needed.

## License & citation

Code: MIT. Please cite the Zenodo DOI (see `CITATION.cff`). The data contain OpenStreetMap contributions (© OpenStreetMap contributors, ODbL) and Copernicus Sentinel data.
