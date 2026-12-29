"""Land Parcel Valuation – Web GIS Decision Support System (Streamlit + Folium).

Fully standalone backend: model, data, feature layers, upload, retraining, prediction
and map generation all run locally. No GEE / Google Maps / external data APIs.
Run:  streamlit run app/streamlit_app.py
"""
import hmac
import io
import json
import os
import sys
from pathlib import Path

import branca.colormap as bcm
import folium
import geopandas as gpd
import matplotlib
import matplotlib.image
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from rasterio.warp import Resampling, calculate_default_transform, reproject
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from src import features as F  # noqa: E402
from src import model_utils as M  # noqa: E402

st.set_page_config(page_title="Land Parcel Valuation DSS", page_icon="🗺️", layout="wide")

# =========================================================================== header (every page)
APP_CSS = """<style>
.block-container {padding-top: 3rem; padding-bottom: 1rem;}
h2.app-title {margin: 0 0 .1rem 0; padding: 0; font-size: 1.75rem;}
.app-meta {font-size: .86rem; color: #444; margin-bottom: .45rem; line-height: 1.5;}
.app-meta b {color: #1a6e3a;}
.app-disclaimer {background: #fff8e1; border-left: 4px solid #f0a500; padding: .35rem .75rem;
                 font-size: .84rem; border-radius: 4px; margin-bottom: .6rem;}
div[data-testid="stMetricValue"] {font-size: 1.45rem;}
.howto {background: #f3f8f4; border: 1px solid #d4e8da; border-radius: 8px; padding: .8rem 1rem; font-size: .9rem;}
.howto ol {margin: .3rem 0 .3rem 1.1rem; padding: 0;}
</style>"""


def header():
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(f"<h2 class='app-title'>🗺️ {C.PROJECT_TITLE}</h2>", unsafe_allow_html=True)
    st.markdown(f"<div class='app-meta'><b>Study area:</b> {C.STUDY_AREA_NAME} &nbsp;·&nbsp; <b>Group members:</b> "
                + ", ".join(f"{n} ({no})" for n, no in C.STUDENTS)
                + f"<br><b>Supervisor:</b> {C.SUPERVISOR} &nbsp;·&nbsp; {C.COURSE}</div>", unsafe_allow_html=True)
    st.markdown("<div class='app-disclaimer'>⚠️ <b>Disclaimer:</b> results are statistical guidance only and are "
                "<b>not an official appraisal</b> by a licensed valuation expert (SPK lisanslı değerleme uzmanı)."
                "</div>", unsafe_allow_html=True)
    if C.DEMO_FLAG.exists():
        st.error("🧪 DEMO DATA: the listings and remote-sensing layers currently loaded are SYNTHETIC "
                 "(pipeline test only).")


def footer_sidebar():
    st.sidebar.markdown("---")
    st.sidebar.caption(f"**{C.PROJECT_TITLE}**  \n" + "  \n".join(n for n, _ in C.STUDENTS)
                       + f"  \nSupervisor: {C.SUPERVISOR}  \n{C.COURSE}")


# =========================================================================== cached data
@st.cache_resource
def get_bundle(version):
    return M.load_bundle(version)


@st.cache_resource
def get_stack(mtime):
    return F.read_stack(res=C.APP_GRID_RES_M)  # display grid; point valuations sample the 30 m stack


def stack_mtime():
    return C.STACK_TIF.stat().st_mtime


@st.cache_data
def to_wgs84(arr, _profile, key):
    """Reproject a UTM grid to EPSG:4326 for display; returns array + leaflet bounds."""
    src_crs, tr = _profile["crs"], _profile["transform"]
    h, w = arr.shape
    left, top = tr.c, tr.f
    right, bottom = left + tr.a * w, top + tr.e * h
    dt, dw, dh = calculate_default_transform(src_crs, "EPSG:4326", w, h, left, bottom, right, top)
    out = np.full((dh, dw), np.nan, dtype="float32")
    reproject(arr.astype("float32"), out, src_transform=tr, src_crs=src_crs, dst_transform=dt,
              dst_crs="EPSG:4326", resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    bounds = [[dt.f + dt.e * dh, dt.c], [dt.f, dt.c + dt.a * dw]]
    return out, bounds


@st.cache_data
def grid_prediction(version, mtime, ref_json, overrides_key=None):
    b = get_bundle(version)
    stack, profile = get_stack(mtime)
    return M.predict_grid(b, stack, profile, json.loads(ref_json))


@st.cache_data
def listings_with_predictions(version, mtime):
    b = get_bundle(version)
    df = M.assemble_training_data()
    pred_in = M.predict_df(b, df)
    oof = b.get("oof_pred", {})
    df["pred_tl_m2"] = [oof.get(i, p) for i, p in zip(df["id"], pred_in)]
    df["fiyat_tl"] = df["unit_tl_m2"] * df["m2"]
    df["ratio"] = df["unit_tl_m2"] / df["pred_tl_m2"]
    ratios = M.usable_ratios(df.loc[df["id"].isin(oof), "ratio"])  # honest (out-of-fold) errors only
    rng = M.fair_range(ratios)
    df["value_class"] = df["ratio"].map(lambda r: M.price_label(r, rng))
    return df, ratios


CLASS_COLORS = {"Underpriced": "#1a9641", "Fair": "#fdae61", "Overpriced": "#d7191c", "Check data": "#7f7f7f"}


def pred_range(unit_pred):
    """Empirical uncertainty: spread of (asking ÷ out-of-fold prediction) over the training listings."""
    (p25, p75), (p10, p90) = M.fair_range(RATIOS, 0.5), M.fair_range(RATIOS, 0.8)
    return {"p25": unit_pred * p25, "p75": unit_pred * p75, "p10": unit_pred * p10, "p90": unit_pred * p90}


INDEX_CLASSES = C.INDEX_CLASSES
INDEX_CMAP = matplotlib.colors.ListedColormap(C.INDEX_COLORS, name="index_classes")
if "index_classes" not in matplotlib.colormaps:
    matplotlib.colormaps.register(INDEX_CMAP)


def index_legend_html():
    return "Price index: " + " &nbsp;".join(
        f"<span style='background:{col};border:1px solid #888'>&nbsp;&nbsp;&nbsp;</span> {name}"
        for (name, _, _), col in zip(C.INDEX_CLASSES, C.INDEX_COLORS))


def colorize(arr, cmap, vmin, vmax, low=None):
    norm = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
    rgba = (matplotlib.colormaps[cmap](np.nan_to_num(norm)) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isfinite(arr), 190, 0)
    if low is not None:
        rgba[..., 3] = np.where(low > 0.5, rgba[..., 3] * 0.35, rgba[..., 3])  # far from every listing
    return rgba


@st.cache_data
def s2_overlay():
    """Offline Sentinel-2 basemap as a data URL (encoded once, not on every rerun) + WGS84 bounds."""
    import base64
    img = next((p for p in (C.LAYERS / "s2_rgb_basemap.jpg", C.LAYERS / "s2_rgb_basemap.png") if p.exists()), None)
    bj = C.LAYERS / "s2_rgb_bounds.json"
    if img is None or not bj.exists():
        return None, None
    mime = "jpeg" if img.suffix == ".jpg" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(img.read_bytes()).decode(), json.loads(bj.read_text())


def base_map(basemap):
    lon0, lat0, lon1, lat1 = C.BBOX
    m = folium.Map(location=[(lat0 + lat1) / 2, (lon0 + lon1) / 2], zoom_start=11, tiles=None,
                   control_scale=True)
    url, bounds = s2_overlay()
    if basemap == BASEMAPS[2] and url:
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Sentinel-2 RGB (local)", opacity=1).add_to(m)
    elif basemap == BASEMAPS[0]:
        folium.TileLayer("OpenStreetMap", name="Streets (OpenStreetMap)").add_to(m)
    elif basemap == BASEMAPS[1]:
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery", name="Satellite (Esri)").add_to(m)
    return m


# display backgrounds only - no data or model input comes from the online tiles
_s2f = C.LAYERS / "s2_date.txt"
S2_DATE = _s2f.read_text().strip() if _s2f.exists() else "n/a"
BASEMAPS = ["Streets (online tiles)", "Satellite imagery (online tiles)",
            f"Local Sentinel-2, {S2_DATE} (offline)", "None (offline)"]


@st.cache_data(max_entries=64)
def grid_overlay_url(a84, lat_bounds, cmap, vmin, vmax, low84=None):
    """Colour + Web-Mercator-stretch + PNG-encode a grid once; reruns reuse the data URL."""
    from folium.utilities import image_to_url, mercator_transform
    return image_to_url(mercator_transform(colorize(a84, cmap, vmin, vmax, low84), lat_bounds, origin="upper"),
                        origin="upper")


def add_grid(m, arr, profile, key, cmap, vmin, vmax, caption, name, legend=True):
    a84, bounds = to_wgs84(arr, profile, key)
    low84 = to_wgs84(LOW_CONF.astype("float32"), profile, "low")[0] if FADE else None
    url = grid_overlay_url(a84, (bounds[0][0], bounds[1][0]), cmap, float(vmin), float(vmax), low84)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name=name, opacity=GRID_OPACITY).add_to(m)
    if not legend:
        return
    cm = bcm.LinearColormap([matplotlib.colors.to_hex(matplotlib.colormaps[cmap](x)) for x in np.linspace(0, 1, 8)],
                            vmin=vmin, vmax=vmax, caption=caption)
    cm.add_to(m)


def add_listings(m, df, label_col="value_class"):
    """All listings as ONE GeoJSON layer (fast to render) with colour by class and a popup."""
    if df.empty:
        return
    d = df.copy()
    d["_color"] = d[label_col].map(CLASS_COLORS).fillna("#3388ff")
    d["Area (m²)"] = d["m2"].map("{:,.0f}".format)
    d["Asking (TL/m²)"] = d["unit_tl_m2"].map("{:,.0f}".format)
    d["Predicted (TL/m²)"] = d["pred_tl_m2"].map("{:,.0f}".format)
    d["Ratio"] = d["ratio"].map("{:.2f}".format)
    fields = ["id", "imar_durumu", "Area (m²)", "Asking (TL/m²)", "Predicted (TL/m²)", "Ratio", label_col]
    gdf = gpd.GeoDataFrame(d[fields + ["_color"]], geometry=gpd.points_from_xy(d["longitude"], d["latitude"]),
                           crs=4326)
    folium.GeoJson(
        gdf.to_json(), name="Listings",
        marker=folium.CircleMarker(radius=5, weight=1, color="black", fill=True, fill_opacity=0.9),
        style_function=lambda f: {"fillColor": f["properties"]["_color"]},
        tooltip=folium.GeoJsonTooltip(["id"], labels=False),
        popup=folium.GeoJsonPopup(fields, aliases=["ID", "İmar", "Area (m²)", "Asking (TL/m²)",
                                                   "Predicted (TL/m²)", "Asking ÷ predicted", "Class"]),
    ).add_to(m)


@st.cache_data
def low_confidence(version, mtime):
    """Grid cells farther than C.LOW_CONF_DIST_M from every listing."""
    lst, _ = listings_with_predictions(version, mtime)
    return F.listing_distance(get_stack(mtime)[1], lst[["x", "y"]]) > C.LOW_CONF_DIST_M


def warn_if_far(feats):
    """Tell the user when a location is far from all listings."""
    d = float(np.hypot(LIST["x"] - feats["x"].iloc[0], LIST["y"] - feats["y"].iloc[0]).min())
    if d > C.LOW_CONF_DIST_M:
        st.warning(f"Low confidence: the nearest listing is {d / 1000:.1f} km away.")


def editing_allowed():
    """Adding data and retraining change the model for every visitor, so a public server needs the team password."""
    if st.get_option("server.address") in ("localhost", "127.0.0.1"):
        return True  # only reachable from this computer
    try:
        pw = st.secrets.get("ADMIN_PASSWORD")
    except Exception:  # noqa: BLE001  (no secrets file)
        pw = None
    pw = pw or os.environ.get("ADMIN_PASSWORD")
    if not pw:
        st.info("🔒 Adding data and retraining are locked on this server: no ADMIN_PASSWORD is set (see README). "
                "You can still check a file against the template.")
        return False
    typed = st.text_input("🔒 Team password (needed to add data and retrain)", type="password")
    if typed and not hmac.compare_digest(typed.encode(), str(pw).encode()):
        st.error("Wrong password.")
    return bool(typed) and hmac.compare_digest(typed.encode(), str(pw).encode())


def legend_html():
    items = "".join(f"<span style='color:{c}'>●</span> {k} &nbsp;" for k, c in CLASS_COLORS.items())
    return f"Listings (asking ÷ predicted, fair = {FAIR[0]:.2f}–{FAIR[1]:.2f}): {items}"


def parcel_inputs(key, b, show_price=False):
    ref = b["reference"]
    c1, c2, c3 = st.columns(3)
    imar = c1.selectbox("İmar durumu", C.IMAR_CLASSES, index=C.IMAR_CLASSES.index(ref["imar_durumu"]), key=key + "i")
    m2 = c2.number_input("Area (m²)", 10.0, 1e7, float(round(ref["m2"])), step=50.0, key=key + "a")
    emsal = c3.number_input("Emsal (KAKS)", 0.0, 10.0, float(ref["emsal"]), step=0.05, key=key + "e")
    c4, c5, c6 = st.columns(3)
    gabari = c4.number_input("Gabari (m)", 0.0, 100.0, float(ref["gabari"]), step=0.5, key=key + "g")
    tapu = c5.selectbox("Tapu durumu", C.TAPU_CLASSES, key=key + "t")
    kimden = c6.selectbox("Kimden", C.KIMDEN_CLASSES, index=1, key=key + "k")
    p = dict(imar_durumu=imar, m2=m2, emsal=emsal, gabari=gabari, tapu_durumu=tapu, kimden=kimden)
    if show_price:
        p["asking"] = st.number_input("Asking price (TL)", 0.0, 1e11, float(round(ref["m2"]) * 10000), step=10000.0,
                                      key=key + "p")
    return p


def before_after_figure(before, after, v_old, v_new):
    """Price-index map before and after retraining + % change map."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a, arr, t in [(ax[0], before, f"Before – v{v_old}"), (ax[1], after, f"After – v{v_new}")]:
        im = a.imshow(C.index_class(arr / np.nanmedian(arr) * 100), cmap=INDEX_CMAP, vmin=-0.5,
                      vmax=len(C.INDEX_CLASSES) - 0.5, interpolation="nearest")
        a.set_title(f"Price index {t}\n(median {np.nanmedian(arr):,.0f} TL/m² = 100)")
        cb = fig.colorbar(im, ax=a, fraction=.046, ticks=range(len(C.INDEX_CLASSES)))
        cb.ax.set_yticklabels([c[0] for c in C.INDEX_CLASSES], fontsize=7)
    ch = (after - before) / before * 100
    lim = max(np.nanpercentile(np.abs(ch), 98), 0.5)
    im = ax[2].imshow(ch, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[2].set_title("Change in predicted TL/m² (%)")
    fig.colorbar(im, ax=ax[2], fraction=.046)
    for a in ax:
        a.set_axis_off()
    fig.tight_layout()
    return fig


def predict_point(b, lat, lon, parcel):
    feats = F.sample_stack([lon], [lat])
    if not F.is_valued(feats):  # outside the district or water
        return None, feats
    row = feats.copy()
    for k, v in parcel.items():
        row[k] = v
    return float(M.predict_df(b, row)[0]), feats


# =========================================================================== app
header()
reg = M.load_registry()
if not reg.get("current") or not C.STACK_TIF.exists():
    st.error("No trained model / feature stack found. Run the pipeline (see README) first.")
    st.stop()
version = reg["current"]
B = get_bundle(version)
MT = stack_mtime()
STACK, PROFILE = get_stack(MT)
LIST, RATIOS = listings_with_predictions(version, MT)
FAIR = M.fair_range(RATIOS)
LOW_CONF = low_confidence(version, MT)
cv = B["metrics_spatial_cv"]

st.sidebar.header("Map settings")
basemap = st.sidebar.radio("Basemap", BASEMAPS, help="Background only. All values come from the local model "
                           "and feature layers; the offline options need no internet.")
GRID_OPACITY = st.sidebar.slider("Value layer opacity", 0.2, 1.0, 0.6, 0.05,
                                 help="Lower it to see streets and imagery under the value grid.")
FADE = st.sidebar.checkbox("Fade low-confidence areas", True,
                           help=f"More than {C.LOW_CONF_DIST_M / 1000:.0f} km from every listing: the model has no nearby "
                                "prices to learn from.")
st.sidebar.markdown(f"**Model:** {B['model_name']} v{B['version']} ({B['trained_at']})  \n"
                    f"Spatial-CV R² = {cv['R2']:.3f}, RMSE = {cv['RMSE']:,.0f} TL/m²  \n"
                    f"Trained on {B['n_train']} listings")
footer_sidebar()


@st.cache_data
def morans_i():
    p = C.OUTPUTS / "morans_i.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def robustness():
    p = C.OUTPUTS / "robustness.json"
    return json.loads(p.read_text()) if p.exists() else None


MI = morans_i()
ROB = robustness()
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Listings", f"{len(LIST):,}", help=f"Manually collected 'Satılık Arsa' listings, {C.STUDY_AREA_NAME}")
k2.metric("Median asking price", f"{LIST['unit_tl_m2'].median():,.0f} TL/m²")
k3.metric(f"Model accuracy ({B['model_name']})", f"R² {cv['R2']:.2f}",
          help=f"Spatial block cross-validation; RMSE {cv['RMSE']:,.0f} TL/m²."
               + (f" Stricter tests of model v1: R² {ROB['nested']['R2']:.2f} when tuning is kept separate from testing, "
                  f"{ROB['blocks']['10 km']['R2_mean']:.2f} with 10 km blocks (far from known listings)." if ROB else ""))
k4.metric("Spatial clustering", f"Moran's I {MI.get('morans_I', float('nan')):.2f}",
          help=f"Global Moran's I of ln(TL/m²), p = {MI.get('p_value', 'n/a')}")
k5.metric("Sentinel-2 image", S2_DATE, help="Google Earth Engine export used for the remote-sensing features")

@st.cache_data(max_entries=4)
def download_files(version, mtime):
    """All download files for one model version, built once (not on every rerun)."""
    out = {}
    lst, _ = listings_with_predictions(version, mtime)
    cols = ["id", "latitude", "longitude", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2",
            "ratio", "value_class"]
    out["listings"] = lst[cols].to_csv(index=False).encode("utf-8-sig")
    _, profile = get_stack(mtime)
    pred_all = grid_prediction(version, mtime, json.dumps({}))
    med_all = np.nanmedian(pred_all)
    for arr, name in [(pred_all, "value_map_tl_m2"), (pred_all / med_all * 100, "price_index")]:
        p = profile.copy(); p.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
        with rasterio.MemoryFile() as mf:
            with mf.open(**p) as dst:
                dst.write(arr.astype("float32"), 1)
            out[name] = mf.read()
    gx, gy = F.grid_xy(pred_all.shape, profile["transform"])
    sub = pd.DataFrame({"x": gx.ravel(), "y": gy.ravel(), "tl_m2": pred_all.ravel()}).dropna()
    pts = gpd.GeoSeries.from_xy(sub.x, sub.y, crs=C.CRS_PROJECTED).to_crs(4326)
    sub["longitude"], sub["latitude"], sub["price_index"] = pts.x.values, pts.y.values, sub["tl_m2"] / med_all * 100
    out["grid"] = sub.round({"x": 0, "y": 0, "tl_m2": 0, "longitude": 6, "latitude": 6, "price_index": 1})         .to_csv(index=False).encode()
    return out


tabs = st.tabs(["🗺️ Value & index map", "💰 Fair-price check", "🔎 Best-value search", "🧪 Scenarios",
                "📤 Upload & retrain", "⬇️ Download", "📊 Model & methods"])

# --------------------------------------------------------------------------- 1. map
with tabs[0]:
    c1, c2, c3 = st.columns([1.3, 1.3, 1])
    layer = c1.radio("Grid layer", ["Price index (median = 100)", "Predicted TL/m²"], horizontal=True)
    map_imar = c2.selectbox("Predictions for imar durumu", C.IMAR_CLASSES,
                            index=C.IMAR_CLASSES.index(B["reference"]["imar_durumu"]))
    with c3.popover("🎛️ Filters", use_container_width=True):
        f_imar = st.multiselect("Show listings with imar", C.IMAR_CLASSES,
                                default=sorted(LIST["imar_durumu"].unique()))
        f_cls = st.multiselect("Listing value class", list(CLASS_COLORS), default=list(CLASS_COLORS))
        idx_cls = st.multiselect("Show grid index classes", [c[0] for c in INDEX_CLASSES],
                                 default=[c[0] for c in INDEX_CLASSES])
    pred = grid_prediction(version, MT, json.dumps({"imar_durumu": map_imar}))
    med = np.nanmedian(grid_prediction(version, MT, json.dumps({})))
    index = pred / med * 100
    keep = np.zeros(index.shape, bool)
    for name, lo, hi in INDEX_CLASSES:
        if name in idx_cls:
            keep |= (index >= lo) & (index < hi)
    m = base_map(basemap)
    if layer.startswith("Price"):
        add_grid(m, np.where(keep, C.index_class(index), np.nan), PROFILE, f"idx{version}{map_imar}{idx_cls}",
                 "index_classes", -0.5, len(C.INDEX_CLASSES) - 0.5, "", "Price index", legend=False)
    else:
        lo, hi = np.nanpercentile(pred, [2, 98])
        add_grid(m, np.where(keep, pred, np.nan), PROFILE, f"tl{version}{map_imar}{idx_cls}", "magma_r", lo, hi,
                 f"Predicted TL/m² ({map_imar})", "Predicted TL/m²")
    sel = LIST[LIST["imar_durumu"].isin(f_imar) & LIST["value_class"].isin(f_cls)]
    add_listings(m, sel)
    folium.LayerControl().add_to(m)
    if layer.startswith("Price"):
        st.markdown(f"<small>{index_legend_html()} — study-area median {med:,.0f} TL/m² = 100</small>",
                    unsafe_allow_html=True)
    st.markdown(f"<small>{legend_html()} — showing {len(sel)} of {len(LIST)} listings. "
                "<b>Click anywhere on the map</b> to value that location.</small>", unsafe_allow_html=True)
    colm, colr = st.columns([2.2, 1])
    with colm:
        out = st_folium(m, height=640, use_container_width=True, returned_objects=["last_clicked"], key="map1")
    with colr:
        st.markdown("#### 📍 Clicked location")
        clk = (out or {}).get("last_clicked")
        if clk:
            ref = {**B["reference"], "imar_durumu": map_imar}
            v, feats = predict_point(B, clk["lat"], clk["lng"], ref)
            if v is None:
                st.info(f"No value here: outside {C.STUDY_AREA_NAME} district, or water.")
            else:
                st.metric("Predicted value", f"{v:,.0f} TL/m²", f"index {v / med * 100:.0f}")
                warn_if_far(feats)
                rg = pred_range(v)
                st.markdown(f"Typical range (50 % of listings): **{rg['p25']:,.0f} – {rg['p75']:,.0f} TL/m²**  \n"
                            f"<small>80 %: {rg['p10']:,.0f} – {rg['p90']:,.0f} TL/m²</small>", unsafe_allow_html=True)
                st.caption(f"{clk['lat']:.5f}, {clk['lng']:.5f} — parcel: {map_imar}, {ref['m2']:.0f} m², "
                           f"emsal {ref['emsal']:.2f}.")
                st.dataframe(feats[C.STACK_BANDS].T.rename(columns={0: "value"}).round(3), height=300)
        else:
            n_cls = LIST["value_class"].value_counts()
            st.markdown(
                "<div class='howto'><b>How to use this map</b><ol>"
                "<li><b>Click anywhere</b> on the map to get the predicted TL/m², its price index and a typical "
                "price range for that location.</li>"
                "<li>Change the <b>imar durumu</b> above to see how zoning changes the value surface.</li>"
                "<li>Use <b>🎛️ Filters</b> to show only some listings or index classes.</li>"
                "<li>Other tabs: check an asking price, search for best-value parcels, run scenarios, "
                "upload data and retrain, download results.</li></ol></div>", unsafe_allow_html=True)
            st.markdown("##### Listings at a glance")
            g1, g2 = st.columns(2)
            g1.metric("Underpriced", int(n_cls.get("Underpriced", 0)))
            g2.metric("Overpriced", int(n_cls.get("Overpriced", 0)))
            g1.metric("Fair", int(n_cls.get("Fair", 0)))
            g2.metric("Check data", int(n_cls.get("Check data", 0)))
            st.caption(f"Price index 100 = study-area median of the value map ({med:,.0f} TL/m²). "
                       f"Fair = asking price {FAIR[0]:.2f}–{FAIR[1]:.2f} times the out-of-fold prediction, the middle "
                       f"{C.FAIR_COVERAGE:.0%} of listings (excluding 'Check data').")

# --------------------------------------------------------------------------- 2. fair price
with tabs[1]:
    st.markdown("Compare an **asking price** with the model's predicted value. "
                "**Fair** = within the model's own typical error, so only prices that stand out are "
                "called underpriced or overpriced.")
    mode = st.radio("Input", ["Select an existing listing", "Enter a new parcel"], horizontal=True)
    cover = st.slider("Fair range: middle share of listings (%)", 50, 90, int(C.FAIR_COVERAGE * 100), 10,
                      help="Higher = more cautious: fewer prices are called underpriced or overpriced.") / 100
    fair = M.fair_range(RATIOS, cover)
    st.caption(f"Fair = asking price between {fair[0]:.2f} and {fair[1]:.2f} times the predicted value.")
    if mode.startswith("Select"):
        ids = list(LIST["id"])
        first_ok = next((i for i, c in zip(LIST["id"], LIST["value_class"]) if c in ("Fair", "Underpriced")), ids[0])
        lid = st.selectbox("Listing", ids, index=ids.index(first_ok))
        r = LIST.set_index("id").loc[lid]
        lat, lon, asking, m2 = r["latitude"], r["longitude"], r["fiyat_tl"], r["m2"]
        unit_pred = r["pred_tl_m2"]
        em = "not stated" if pd.isna(r["emsal"]) else f"{r['emsal']:.2f}"
        st.write(f"İmar **{r['imar_durumu']}**, {m2:,.0f} m², emsal {em}, tapu {r['tapu_durumu']}")
    else:
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", C.BBOX[1], C.BBOX[3], float(C.CITY_CENTRE[1]), format="%.6f")
        lon = c2.number_input("Longitude", C.BBOX[0], C.BBOX[2], float(C.CITY_CENTRE[0]), format="%.6f")
        p = parcel_inputs("fp", B, show_price=True)
        asking, m2 = p.pop("asking"), p["m2"]
        unit_pred, feats = predict_point(B, lat, lon, p)
        if unit_pred:
            warn_if_far(feats)
    if unit_pred:
        ratio = asking / (unit_pred * m2)
        lab = M.price_label(ratio, fair)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Asking", f"{asking:,.0f} TL", f"{asking / m2:,.0f} TL/m²", delta_color="off")
        c2.metric("Predicted value", f"{unit_pred * m2:,.0f} TL", f"{unit_pred:,.0f} TL/m²", delta_color="off")
        c3.metric("Asking ÷ predicted", f"{ratio:.2f}", f"{(ratio - 1) * 100:+.0f}%", delta_color="inverse")
        c4.markdown(f"<div style='background:{CLASS_COLORS[lab]};color:white;padding:18px;border-radius:8px;"
                    f"text-align:center;font-size:24px'><b>{lab.upper()}</b></div>", unsafe_allow_html=True)
        rg = pred_range(unit_pred)
        st.markdown(f"**Model uncertainty:** half of all listings are asked between **{rg['p25'] * m2:,.0f} and "
                    f"{rg['p75'] * m2:,.0f} TL** for a parcel like this (80 %: {rg['p10'] * m2:,.0f} – "
                    f"{rg['p90'] * m2:,.0f} TL). The label is a screening signal, not a verdict.")
        if lab == "Check data":
            st.warning("The asking price is less than ⅓ or more than 3× the predicted value. This usually means a "
                       "share (hisseli) price, a typing error or a special parcel - check the listing before using it.")
        st.caption(f"Model {B['model_name']} v{B['version']} (spatial-CV R² {cv['R2']:.2f}). The range comes from the "
                   "out-of-fold errors of the model on the collected listings.")
        mm = base_map(basemap)
        folium.Marker([lat, lon], tooltip=lab, icon=folium.Icon(color="red")).add_to(mm)
        st_folium(mm, height=350, use_container_width=True, returned_objects=[], key="map2")
    else:
        st.error(f"No value here: outside {C.STUDY_AREA_NAME} district, or water.")

# --------------------------------------------------------------------------- 3. search
with tabs[2]:
    c1, c2, c3 = st.columns(3)
    budget = c1.number_input("Max budget (TL)", 0.0, 1e11, float(LIST["fiyat_tl"].median() * 1.5), step=100000.0)
    amin, amax = c2.slider("Area (m²)", 0, int(LIST["m2"].quantile(.99)) + 1,
                           (0, int(LIST["m2"].quantile(.99)) + 1))
    imars = c3.multiselect("İmar durumu ", C.IMAR_CLASSES, default=sorted(LIST["imar_durumu"].unique()))
    c1, c2 = st.columns([3, 2])
    topn = c1.slider("Show best N", 5, 50, 10)
    hide_chk = c2.checkbox("Hide listings flagged 'Check data'", True,
                           help="Asking price < ⅓ or > 3× the prediction: usually share prices or typing errors")
    res = LIST[(LIST["fiyat_tl"] <= budget) & LIST["m2"].between(amin, amax) & LIST["imar_durumu"].isin(imars)]
    if hide_chk:
        res = res[res["value_class"] != "Check data"]
    res = res.sort_values("ratio").head(topn)
    st.markdown(f"**{len(res)} best-value listings** (lowest asking ÷ predicted ratio first)")
    ms = base_map(basemap)
    add_listings(ms, res)
    for rank, (_, r) in enumerate(res.iterrows(), 1):
        folium.Marker([r["latitude"], r["longitude"]], icon=folium.DivIcon(
            html=f"<div style='font-weight:bold;color:#000;background:#fff;border-radius:50%;width:18px;"
                 f"text-align:center;border:1px solid #000'>{rank}</div>")).add_to(ms)
    view = {}
    if len(res):  # centre + zoom so that all result listings are visible
        span = max(res["latitude"].max() - res["latitude"].min(), res["longitude"].max() - res["longitude"].min(), 0.005)
        view = {"center": [float(res["latitude"].mean()), float(res["longitude"].mean())],
                "zoom": int(np.clip(np.floor(np.log2(360 * 420 / (256 * span))), 8, 15))}  # fit ~420 px
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st_folium(ms, height=480, use_container_width=True, returned_objects=[], key="map3", **view)
    with c2:
        st.dataframe(res[["id", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2", "ratio", "value_class"]]
                     .round(2), hide_index=True, height=480)

# --------------------------------------------------------------------------- 4. scenarios
with tabs[3]:
    st.markdown("Change parcel rules or add new infrastructure and see the change in predicted values.")
    stype = st.radio("Scenario", ["Rezoning (change imar durumu)", "Change emsal (zoning density)",
                                  "Add new facility (exploratory)"], horizontal=True)
    if stype.startswith("Add"):
        st.warning("**Not a forecast.** The model learned where facilities already are, not what building one does to "
                   "prices. Hospitals and schools stand in expensive built-up areas, so the change below mostly means "
                   "\"this place would look more like town\". Do not use it to justify an investment.")
    else:
        st.caption("The change shows how the model prices parcels with different attributes. It is a comparison of "
                   "listings, not a forecast of what a planning decision would do.")
    base_ref = {"imar_durumu": B["reference"]["imar_durumu"]}
    if stype.startswith("Rezoning"):
        c1, c2 = st.columns(2)
        present = [c for c in C.IMAR_CLASSES if (LIST["imar_durumu"] == c).sum() >= 5]
        z_from = c1.selectbox("From (current zoning)", present, index=present.index("Tarla") if "Tarla" in present else 0)
        z_to = c2.selectbox("To (new zoning)", present, index=present.index("Konut") if "Konut" in present else 0)
        base_ref = {"imar_durumu": z_from}
        st.caption("Only zoning classes with at least 5 listings are offered, so the model has seen enough examples.")
    base = grid_prediction(version, MT, json.dumps(base_ref))
    if stype.startswith("Rezoning"):
        new = grid_prediction(version, MT, json.dumps({"imar_durumu": z_to}))
        label = f"rezoning {z_from} → {z_to}"
    elif stype.startswith("Change"):
        n_emsal = int(LIST["emsal"].notna().sum())
        if n_emsal < 30:
            st.warning(f"Emsal was stated in only {n_emsal} of {len(LIST)} listings, so the model could not learn its "
                       "effect and the change below stays near 0 %. Use the **rezoning** scenario for zoning "
                       "questions; upload listings with emsal values and retrain to enable this scenario.")
        st.caption(f"Current (reference) emsal: {B['reference']['emsal']:.2f}")
        new_emsal = st.slider("New emsal for all parcels", 0.1, 4.0,
                              float(min(4.0, round(B["reference"]["emsal"] + 0.5, 2))), 0.05)
        new = grid_prediction(version, MT, json.dumps({**base_ref, "emsal": new_emsal}))
        label = f"emsal {B['reference']['emsal']:.2f} → {new_emsal:.2f}"
    else:
        c1, c2, c3 = st.columns(3)
        fac = c1.selectbox("Facility", {"transport": "Metro / bus station", "park": "Park", "school": "School",
                                         "hospital": "Hospital", "main_road": "Main road junction"}.keys(),
                           format_func=lambda k: {"transport": "Metro / bus station", "park": "Park",
                                                  "school": "School", "hospital": "Hospital",
                                                  "main_road": "Main road junction"}[k])
        slat = c2.number_input("Latitude ", C.BBOX[1], C.BBOX[3], float(st.session_state.get("sc_lat", C.CITY_CENTRE[1] + .02)), format="%.6f")
        slon = c3.number_input("Longitude ", C.BBOX[0], C.BBOX[2], float(st.session_state.get("sc_lon", C.CITY_CENTRE[0] + .03)), format="%.6f")
        x, y = F.to_projected([slon], [slat])
        gx, gy = F.grid_xy(STACK["dist_center"].shape, PROFILE["transform"])
        band = f"dist_{fac}"
        newdist = np.minimum(STACK[band], np.hypot(gx - x[0], gy - y[0])).astype("float32")
        new = M.predict_grid(B, STACK, PROFILE, base_ref, overrides={band: newdist})
        label = f"new {fac} at {slat:.4f}, {slon:.4f}"
    diff = (new - base) / base * 100
    near = None
    if stype.startswith("Add"):
        near = (np.hypot(gx - x[0], gy - y[0]) <= 1000) & np.isfinite(diff)
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean change (study area)", f"{np.nanmean(diff):+.2f}%")
    c2.metric("Max change", f"{np.nanmax(diff):+.2f}%")
    if near is not None:
        c3.metric("Mean change within 1 km", f"{diff[near].mean():+.2f}%" if near.any() else "n/a")
    else:
        c3.metric("Median TL/m² after", f"{np.nanmedian(new):,.0f}", f"{np.nanmedian(new) - np.nanmedian(base):+,.0f}")
    ms = base_map(basemap)
    lim = max(abs(np.nanpercentile(diff, 1)), abs(np.nanpercentile(diff, 99)), 0.5)
    add_grid(ms, diff, PROFILE, f"sc{label}{version}", "RdBu_r", -lim, lim, f"Change in predicted value (%) – {label}",
             "Scenario change")
    if stype.startswith("Add"):
        folium.Marker([slat, slon], tooltip="New facility", icon=folium.Icon(color="green", icon="star")).add_to(ms)
    if stype.startswith("Add"):
        st.caption("Click the map to place the new facility.")
    o = st_folium(ms, height=520, use_container_width=True, returned_objects=["last_clicked"], key="map4")
    if o and o.get("last_clicked") and stype.startswith("Add"):
        lc = o["last_clicked"]
        if (round(lc["lat"], 6), round(lc["lng"], 6)) != (round(slat, 6), round(slon, 6)):
            st.session_state["sc_lat"], st.session_state["sc_lon"] = lc["lat"], lc["lng"]
            st.rerun()

# --------------------------------------------------------------------------- 5. upload & retrain
with tabs[4]:
    CAN_EDIT = editing_allowed()
    st.markdown("#### 1 · Templates")
    tmpl = pd.DataFrame([{"latitude": 39.79, "longitude": 32.80, "imar_durumu": "Konut", "m2": 500,
                          "fiyat_tl": 5000000, "kaks_emsal": 1.0, "gabari": 9.5, "tapu_durumu": "Müstakil Parsel",
                          "kimden": "Sahibinden", "ilan_tarihi": "2026-11-20"}])
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Listings template (CSV)", tmpl.to_csv(index=False).encode("utf-8-sig"), "listings_template.csv")
    c2.download_button("⬇️ Feature data template (CSV)", pd.DataFrame([{"latitude": 39.79, "longitude": 32.80,
                       "name": "new school"}]).to_csv(index=False).encode("utf-8-sig"), "features_template.csv")
    st.caption(f"Coordinates in WGS84 decimal degrees inside the study area (lat {C.BBOX[1]}–{C.BBOX[3]}, "
               f"lon {C.BBOX[0]}–{C.BBOX[2]}). İmar values: {', '.join(C.IMAR_CLASSES)}. GeoJSON with point "
               "geometry and the same properties is also accepted.")

    def read_upload(f):
        if f.name.lower().endswith((".geojson", ".json")):
            g = gpd.read_file(f)
            if g.crs and g.crs.to_epsg() != 4326:
                g = g.to_crs(4326)
            if not (g.geom_type == "Point").all():
                return g, None
            df = pd.DataFrame(g.drop(columns="geometry"))
            df["longitude"], df["latitude"] = g.geometry.x, g.geometry.y
            return g, df
        return None, pd.read_csv(f, dtype=str, encoding="utf-8-sig")

    st.markdown("#### 2 · Upload new listings (labels)")
    up = st.file_uploader("Listings CSV / GeoJSON", type=["csv", "geojson", "json"], key="upl")
    if up:
        try:
            _, raw = read_upload(up)
            if raw is None:
                st.error("GeoJSON must contain Point geometries.")
            else:
                if "kaks_emsal" not in raw and "emsal" in raw:
                    raw["kaks_emsal"] = raw["emsal"]
                miss = [c for c in M.REQUIRED_COLS if c not in raw.columns]
                if miss:
                    st.error(f"Missing required column(s): {', '.join(miss)}. Use the template.")
                else:
                    df = M.clean_listings(raw)
                    errs = M.validate_listings(df)
                    bad_rows = {int(e.split()[1].rstrip(":")) - 2 for e in errs if e.startswith("Row")}
                    ok = df.drop(index=list(bad_rows), errors="ignore")
                    if errs:
                        st.error(f"{len(errs)} problem(s) found:\n\n" + "\n".join(f"- {e}" for e in errs[:30]))
                    st.success(f"{len(ok)} valid row(s) of {len(df)}.")
                    st.dataframe(ok.head(20))
                    if len(ok) and st.button(f"➕ Add {len(ok)} valid listing(s) to the training data",
                                             disabled=not CAN_EDIT):
                        path = C.UPLOADS / "new_listings.csv"
                        prev = pd.read_csv(path) if path.exists() else pd.DataFrame()
                        start = len(prev) + 1
                        ok = ok.assign(id=[f"U{start + i:04d}" for i in range(len(ok))])
                        cols = ["id", "latitude", "longitude", "unit_tl_m2", "m2", "emsal", "gabari",
                                "imar_durumu", "tapu_durumu", "kimden"]
                        pd.concat([prev, ok[cols]]).to_csv(path, index=False)
                        st.cache_data.clear()
                        st.success(f"Saved. {start - 1 + len(ok)} uploaded listings in total. Now retrain (step 4).")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")

    st.markdown("#### 3 · Upload feature data (new schools, parks, stations, roads …)")
    c1, c2 = st.columns([1, 2])
    flayer = c1.selectbox("Feature layer", C.OSM_LAYERS)
    fup = c2.file_uploader("Feature CSV (latitude, longitude) or GeoJSON (points / lines / polygons)",
                           type=["csv", "geojson", "json"], key="fupl")
    if fup:
        try:
            g, df = read_upload(fup)
            if g is None:
                if not {"latitude", "longitude"} <= set(df.columns):
                    raise ValueError("CSV needs 'latitude' and 'longitude' columns.")
                df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
                df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
                if df[["latitude", "longitude"]].isna().any().any():
                    raise ValueError("Some coordinates are empty or not numeric.")
                g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
            b = g.to_crs(4326).total_bounds
            lon0, lat0, lon1, lat1 = C.BBOX
            if b[0] > lon1 + .1 or b[2] < lon0 - .1 or b[1] > lat1 + .1 or b[3] < lat0 - .1:
                raise ValueError("Features are outside the study area (check CRS / lat-lon order).")
            st.success(f"{len(g)} valid feature(s) for layer '{flayer}'.")
            if st.button(f"➕ Add to '{flayer}' and recompute dist_{flayer}", disabled=not CAN_EDIT):
                extra = C.UPLOADS / f"extra_{flayer}.gpkg"
                g = g[["geometry"]].to_crs(C.CRS_PROJECTED)
                if extra.exists():
                    g = pd.concat([gpd.read_file(extra), g])
                gpd.GeoDataFrame(g, crs=C.CRS_PROJECTED).to_file(extra, driver="GPKG")
                F.update_distance_band(flayer)
                st.cache_data.clear(); st.cache_resource.clear()
                st.success("Feature layer updated. Retrain to refresh the model.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Feature upload rejected: {e}")

    st.markdown("#### 4 · Retrain the model and update maps")
    n_up = len(pd.read_csv(C.UPLOADS / "new_listings.csv")) if (C.UPLOADS / "new_listings.csv").exists() else 0
    st.write(f"Current model **{B['model_name']} v{version}** ({B['trained_at']}), trained on {B['n_train']} "
             f"listings. Uploaded listings waiting: **{n_up}**.")
    st.caption("Retraining re-runs the spatial cross-validation, refits the model and re-predicts the whole "
               f"{C.GRID_RES_M} m grid: about 1 minute locally and 3–5 minutes on the free hosted server.")
    if st.button("🔁 Retrain, re-predict and regenerate maps", type="primary", disabled=not CAN_EDIT):
        import time
        t0 = time.time()
        bar = st.progress(0.0, text="Starting …")
        with st.status("Retraining the model …", expanded=True) as status:
            def progress(step, text, total=5):
                status.update(label=f"Step {step}/{total - 1}: {text} …")
                st.write(f"**{step}/{total - 1}** · {text} … _(started at {time.time() - t0:,.0f} s)_")
                bar.progress((step - 1) / (total - 1), text=f"Step {step}/{total - 1}: {text}")
            old = B
            nb = M.retrain(old, note=f"retrained with {n_up} uploaded listings", progress=progress)
            bar.progress(1.0, text=f"Done in {time.time() - t0:,.0f} s")
            status.update(label=f"Model v{nb['version']} ready ({time.time() - t0:,.0f} s)", state="complete",
                          expanded=False)
        st.cache_data.clear(); st.cache_resource.clear()
        st.session_state["last_retrain"] = (old["version"], nb["version"])
        st.session_state["last_retrain_s"] = time.time() - t0
        st.rerun()
    if "last_retrain" in st.session_state:
        o, n = st.session_state["last_retrain"]
        ob, nb = get_bundle(o), get_bundle(n)
        secs = st.session_state.get("last_retrain_s")
        st.success(f"Model updated v{o} → v{n}" + (f" in {secs:,.0f} s" if secs else ""))
        cmp_ = pd.DataFrame({f"Before (v{o}, {ob['trained_at']})": {**ob["metrics_spatial_cv"], "n_train": ob["n_train"]},
                             f"After (v{n}, {nb['trained_at']})": {**nb["metrics_spatial_cv"], "n_train": nb["n_train"]}})
        st.dataframe(cmp_.round(3))
        bp = grid_prediction(o, MT, json.dumps({}))
        npred = grid_prediction(n, MT, json.dumps({}))
        st.write(f"Median predicted value: {np.nanmedian(bp):,.0f} → {np.nanmedian(npred):,.0f} TL/m² "
                 "(the value map and price index on the first tab now use the new model).")
        st.pyplot(before_after_figure(bp, npred, o, n))
    st.markdown("##### Model version history")
    st.dataframe(pd.DataFrame(M.load_registry()["versions"]), hide_index=True)

# --------------------------------------------------------------------------- 6. downloads
with tabs[5]:
    st.markdown("Download the valuation results of the current model "
                f"(**{B['model_name']} v{version}**, {B['trained_at']}).")
    out_cols = ["id", "latitude", "longitude", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2",
                "ratio", "value_class"]
    files = download_files(version, MT)
    st.download_button("⬇️ Listing valuations (CSV)", files["listings"], f"listing_valuations_v{version}.csv")
    for name in ("value_map_tl_m2", "price_index"):
        st.download_button(f"⬇️ {name}.tif (GeoTIFF, {C.APP_GRID_RES_M} m, {C.CRS_PROJECTED}, model v{version})",
                           files[name], f"{name}_v{version}_{C.APP_GRID_RES_M}m.tif")
    for name in ("value_map_tl_m2", "price_index"):  # full-resolution maps, rewritten by every retraining
        f30 = C.OUTPUTS / f"{name}.tif"
        if f30.exists():
            with rasterio.open(f30) as src:
                v30 = src.tags().get("MODEL_VERSION", "?")
            st.download_button(f"⬇️ {name}.tif (GeoTIFF, {C.GRID_RES_M} m, model v{v30})", f30.read_bytes(),
                               f"{name}_v{v30}_{C.GRID_RES_M}m.tif")
    st.download_button(f"⬇️ Grid valuations (CSV, {C.APP_GRID_RES_M} m)", files["grid"],
                       f"grid_valuations_v{version}.csv")

# --------------------------------------------------------------------------- 7. methods
with tabs[6]:
    st.markdown("#### Model comparison (spatial block cross-validation)")
    if (C.OUTPUTS / "model_comparison.csv").exists():
        st.dataframe(pd.read_csv(C.OUTPUTS / "model_comparison.csv").round(3), hide_index=True)
    if ROB:
        st.markdown("#### Stricter accuracy tests (model v1)")
        st.dataframe(pd.DataFrame(
            [("Tuning kept separate from testing (nested CV)", ROB["nested"]["R2"], ROB["nested"]["RMSE"])]
            + [(f"{k} blocks, mean of 10 random fold splits", v["R2_mean"], v["RMSE_mean"]) for k, v in ROB["blocks"].items()]
            + [("Simple baseline: 8 nearest listings", ROB["baseline_nearest_listings"]["R2"],
                ROB["baseline_nearest_listings"]["RMSE"])],
            columns=["Test", "R²", "RMSE (TL/m²)"]).round({"R²": 2, "RMSE (TL/m²)": 0}), hide_index=True)
        st.caption("The table above is slightly optimistic because the same folds were used to choose the settings. "
                   "Accuracy falls with distance from known listings.")
    for fig, cap in [("shap_summary.png", "SHAP summary of the best model"), ("tuning.png", "Hyper-parameter tuning (spatial CV)"), ("obs_vs_pred.png", "Observed vs predicted"),
                     ("morans_lisa.png", "Global Moran's I and LISA clusters"), ("value_map.png", "Value map")]:
        if (C.FIGURES / fig).exists():
            st.image(str(C.FIGURES / fig), caption=cap)
    if (C.PROCESSED / "data_dictionary.md").exists():
        with st.expander("Data dictionary"):
            st.markdown((C.PROCESSED / "data_dictionary.md").read_text(encoding="utf-8"))
    st.caption("Backend is standalone: features are sampled locally from data/layers/feature_stack.tif "
               "(GEE rasters + OSM vectors stored in the repository). No external API is called at run time.")
