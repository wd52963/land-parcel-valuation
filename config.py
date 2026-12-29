"""Central configuration. EDIT THE TEAM + STUDY AREA SECTION ONLY.

Every script, the Streamlit app and the report read their settings from here,
so names / study area are changed in exactly one place.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# TEAM + STUDY AREA  (edit me)
# ----------------------------------------------------------------------------
PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
COURSE = "CME434 Geographic Information Systems, Karabük University"
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
STUDENTS = [  # (full name, student number) - then run:  python sync_metadata.py
    ("Mahmoud Mohammad", "2210213588"),
    ("Mohamad Moamen Attia", "2210213604"),
    ("Moamen Mohamad", "2210213584"),
]
GITHUB_URL = "https://github.com/wd52963/land-parcel-valuation"
HOSTED_URL = "https://golbasi-land-valuation.streamlit.app"
ZENODO_DOI = "10.5281/zenodo.25130859"  # concept DOI: always resolves to the latest version

STUDY_AREA_NAME = "Gölbaşı, Ankara"
# lon_min, lat_min, lon_max, lat_max  (keep identical to gee/export_features.js)
BBOX = (32.55, 39.38, 33.08, 39.88)  # extent of the feature layers; maps are clipped to DISTRICT_NAME
DISTRICT_NAME = "Gölbaşı"               # OSM name of the admin_level=6 boundary used to clip the maps
CITY_CENTRE = (32.8030, 39.7900)          # lon, lat of the district centre (belediye)
CRS_PROJECTED = "EPSG:32636"              # UTM zone 36N (use 32635 west of 30°E, 32637 east of 36°E)
LISTING_COLLECTION_PERIOD = ("2026-12-08", "2026-12-29")  # manual collection on emlakjet.com
LISTING_SOURCE = "emlakjet.com"            # website the listings were read from (manually)
S2_PERIOD = ("2026-06-01", "2026-11-30")   # Sentinel-2 composite period (= START/END in the GEE script)
VIIRS_PERIOD = "last 12 months available at export (printed in GEE console, e.g. 2025-11 → 2026-10)"

# ----------------------------------------------------------------------------
# MODELLING SETTINGS
# ----------------------------------------------------------------------------
GRID_RES_M = 30            # value-map grid resolution (analysis + official GeoTIFF outputs)
APP_GRID_RES_M = 90        # coarser display grid in the web app (speed / 1 GB cloud memory); point values stay 30 m
FOCAL_RADIUS_M = 150       # remote-sensing "mean around each point" radius
BLOCK_SIZE_M = 2000        # spatial block size for block cross-validation
N_FOLDS = 5
TUNING_ITER = 20         # random hyper-parameter configurations per model (+1 default baseline)
LOW_CONF_DIST_M = 2000     # farther than this (= one CV block) from every listing -> drawn faded, "low confidence"
REPOST_DIST_M = 30         # same price + area within this distance = the same parcel advertised twice
FAIR_COVERAGE = 0.50       # 'Fair' = middle 50 % of asking ÷ out-of-fold prediction, i.e. the model's own typical error
SUSPECT_RATIO = (1 / 3, 3.0)  # asking ÷ predicted outside this range -> 'Check data' (likely share price / typo)
# Price-index classes (median = 100). Ratio-symmetric breaks (×0.5, ×0.8, ×1.25, ×2) because land prices
# span two orders of magnitude between the town and rural fields.
INDEX_CLASSES = [("Very low (<50)", 0, 50), ("Low (50–80)", 50, 80), ("Average (80–125)", 80, 125),
                 ("High (125–200)", 125, 200), ("Very high (>200)", 200, 1e12)]
INDEX_COLORS = ["#1a9850", "#a6d96a", "#ffffbf", "#fdae61", "#d73027"]


def index_class(index):
    """Price index -> class number 0..4 (NaN stays NaN)."""
    import numpy as np
    k = np.digitize(index, [c[1] for c in INDEX_CLASSES[1:]]).astype(float)
    return np.where(np.isfinite(index), k, np.nan)
RANDOM_STATE = 42

IMAR_CLASSES = ["Konut", "Ticari", "Ticari + Konut", "Villa", "Sanayi", "Turizm",
                "Tarla", "Bağ & Bahçe", "Depo & Antrepo", "Diğer"]
TAPU_CLASSES = ["Müstakil Parsel", "Hisseli Tapu", "Kat İrtifakı", "Tahsis Tapu",
                "Zilliyet", "Belirtilmemiş"]
KIMDEN_CLASSES = ["Sahibinden", "Emlak Ofisinden", "İnşaat Firmasından", "Bankadan"]

# Raster bands exported from Google Earth Engine (order = band order in gee_features.tif)
GEE_BANDS = ["ndvi", "ndbi", "mndwi", "viirs", "elevation", "slope",
             "built", "built_change", "landcover"]
FOCAL_BANDS = ["ndvi", "ndbi", "mndwi", "viirs", "elevation", "slope", "built", "built_change"]
# OSM layers -> distance features
OSM_LAYERS = ["main_road", "transport", "school", "hospital", "park", "water"]
# Download margin around BBOX (degrees): the nearest facility of a cell near the edge can lie outside BBOX.
# Rare facilities need a wide margin; src/step2 checks that every margin is large enough.
OSM_MARGIN_DEG = {"main_road": 0.15, "transport": 0.12, "school": 0.25, "hospital": 0.50, "park": 0.20, "water": 0.15}

RS_FEATURES = ["ndvi", "ndbi", "mndwi", "viirs", "elevation", "slope",
               "builtup_share", "built_change", "landcover"]
DIST_FEATURES = ["dist_center"] + [f"dist_{k}" for k in OSM_LAYERS]
STACK_BANDS = RS_FEATURES + DIST_FEATURES
# feature_stack.tif stores scaled integers (value × scale, Int32) - lossless at this precision and
# ~3x smaller than float32, so the backend fits in GitHub (<100 MB/file). Distances: 1 m.
STACK_SCALE = {"ndvi": 1000, "ndbi": 1000, "mndwi": 1000, "viirs": 100, "elevation": 10, "slope": 100,
               "builtup_share": 1000, "built_change": 10, "landcover": 1}
STACK_NODATA = -2147483648
WATER_CLASS = 80           # ESA WorldCover "permanent water bodies": not valued
AD_NUMERIC = ["log_area", "emsal", "gabari"]
AD_CATEGORICAL = {"imar_durumu": IMAR_CLASSES, "tapu_durumu": TAPU_CLASSES, "kimden": KIMDEN_CLASSES}

# ----------------------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW_LISTINGS = DATA / "private" / "listings.csv"          # private (git-ignored): has URL + İlan No
LISTING_TEMPLATE = DATA / "raw" / "listings_template.csv"
LAYERS = DATA / "layers"
GEE_TIF = LAYERS / "gee_features.tif"
S2_RGB_TIF = LAYERS / "s2_rgb.tif"
OSM_GPKG = LAYERS / "osm_layers.gpkg"
STACK_TIF = LAYERS / "feature_stack.tif"
DISTRICT = LAYERS / "district.geojson"      # district boundary (OSM), clips the value maps
PROCESSED = DATA / "processed"
UPLOADS = PROCESSED / "uploads"
MODELS = ROOT / "models"
REGISTRY = MODELS / "registry.json"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
DEMO_FLAG = DATA / "DEMO_DATA"   # exists only while synthetic demo data is loaded

for _p in (DATA / "private", DATA / "raw", LAYERS, PROCESSED, UPLOADS, MODELS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)


def team_line() -> str:
    return ", ".join(n for n, _ in STUDENTS)
