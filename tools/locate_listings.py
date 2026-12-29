"""Click-to-locate helper for MANUAL coordinate entry (data-preparation tool, not part of the app).

You look at each listing yourself (Emlakjet page / TKGM Parsel Sorgu in your browser) and click the
parcel on a satellite map. The tool only saves your clicks - it never opens or reads any website.

    streamlit run tools/locate_listings.py
    streamlit run tools/locate_listings.py -- new_listings.xlsx     (another workbook in data/private)

Clicks are saved to data/private/coords_<your name>.csv (one file per person, so two people can
work at the same time on different row ranges). src/model_utils.load_raw_listings() merges these
files into listings.xlsx automatically - you never have to copy coordinates by hand.
"""
import difflib
import json
import re
import sys
import unicodedata
from datetime import date, datetime
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

XLSX = C.DATA / "private" / (sys.argv[1] if len(sys.argv) > 1 else "listings.xlsx")
PLACES = C.DATA / "layers" / "places.geojson"
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"


def fold(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("ı", "i").strip()


@st.cache_data
def load_rows(mtime):  # mtime -> re-read automatically whenever listings.xlsx is saved
    df = pd.read_excel(XLSX, sheet_name="listings", dtype=str, skiprows=[1]).dropna(subset=["ilan_no"])
    df["sheet_row"] = df.index + 3          # row number as seen in Excel
    return df.reset_index(drop=True)


@st.cache_data
def load_places():
    if not PLACES.exists():
        return {}
    out = {}
    for f in json.loads(PLACES.read_text(encoding="utf-8"))["features"]:
        lon, lat = f["geometry"]["coordinates"]
        if C.BBOX[0] <= lon <= C.BBOX[2] and C.BBOX[1] <= lat <= C.BBOX[3]:
            out.setdefault(fold(f["properties"]["name"]), (lat, lon))
    return out


def saved_all():
    files = sorted((C.DATA / "private").glob("coords_*.csv"))
    if not files:
        return pd.DataFrame(columns=["ilan_no", "latitude", "longitude", "status"])
    return pd.concat([pd.read_csv(f, dtype=str) for f in files]).drop_duplicates("ilan_no", keep="last")


def save(path, rec):
    pd.DataFrame([rec]).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


st.set_page_config("Locate listings", layout="wide")
st.title("Locate listings - click the parcel")
st.caption(f"{C.PROJECT_TITLE}  |  data-preparation tool, private (never deployed)")

rows, places = load_rows(XLSX.stat().st_mtime), load_places()
with st.sidebar:
    who = st.text_input("Your name (collector)", key="who").strip()
    lo, hi = st.slider("Excel rows you are doing", 3, int(rows.sheet_row.max()),
                       (3, int(rows.sheet_row.max())))
    redo = st.checkbox("Show rows already located too", False)
if not who:
    st.info("Type your name in the sidebar to start.")
    st.stop()
out = C.DATA / "private" / f"coords_{re.sub(r'[^A-Za-z0-9]+', '_', fold(who))}.csv"
done = saved_all()
todo = rows[(rows.sheet_row >= lo) & (rows.sheet_row <= hi)]
has_xy = todo["coords"].notna() | todo.get("latitude", pd.Series(index=todo.index)).notna()
if not redo:
    todo = todo[~todo.ilan_no.isin(done.ilan_no) & ~has_xy]
n_range = int(((rows.sheet_row >= lo) & (rows.sheet_row <= hi)).sum())
st.sidebar.progress(1 - len(todo) / max(n_range, 1), f"{n_range - len(todo)} / {n_range} done in your range")
st.sidebar.write(f"All rows located (both people): **{len(done[done.status != 'skip'])} / {len(rows)}**")
if todo.empty:
    st.success("All rows in your range are done. Send your coords_*.csv file to the person who runs the pipeline.")
    st.stop()

r = todo.iloc[0]
mah = r.get("mahalle") if pd.notna(r.get("mahalle")) else None
guess = None
if mah:
    m = difflib.get_close_matches(fold(mah), list(places), n=1, cutoff=0.75)
    guess = places[m[0]] if m else None
centre = guess or (C.CITY_CENTRE[1], C.CITY_CENTRE[0])

a, b = st.columns([1, 2])
with a:
    st.subheader(f"Excel row {r.sheet_row}  ·  İlan {r.ilan_no}")
    st.write(f"**Mahalle:** {mah or '? (see listing)'}  \n**İmar:** {r.imar_durumu}  ·  **m²:** {r.m2}  "
             f"·  **Fiyat:** {float(r.fiyat_tl):,.0f} TL")
    if pd.notna(r.get("ada")):
        st.write(f"**Ada {r.ada} / Parsel {r.parsel}**")
        st.markdown("1. [TKGM Parsel Sorgu](https://parselsorgu.tkgm.gov.tr/) → İl *Ankara*, İlçe *Gölbaşı*, "
                    f"Mahalle *{mah or '?'}*, Ada *{r.ada}*, Parsel *{r.parsel}*")
        st.markdown("2. Find the same parcel on the satellite map → click its centre.")
    else:
        st.markdown(f"1. [Open the listing]({r.url}) → scroll to its map (Konum).")
        st.markdown("2. Find the same spot on the satellite map → click it.")
    st.caption("Or paste coordinates from Google Maps right-click instead of clicking:")
    pasted = st.text_input("lat, lon", key=f"paste_{r.ilan_no}")

with b:
    fmap = folium.Map(location=centre, zoom_start=15 if guess else 12, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OSM streets").add_to(fmap)
    folium.TileLayer(ESRI.format("World_Imagery"), attr="Esri World Imagery", name="Satellite").add_to(fmap)  # default
    folium.TileLayer(ESRI.format("Reference/World_Boundaries_and_Places"), attr="Esri", name="Labels",
                     overlay=True).add_to(fmap)
    for _, d in done[done.status != "skip"].iterrows():
        folium.CircleMarker([float(d.latitude), float(d.longitude)], radius=3, color="yellow",
                            tooltip=str(d.ilan_no)).add_to(fmap)
    click = st.session_state.get(f"click_{r.ilan_no}")
    if click:
        folium.Marker(click, icon=folium.Icon(color="red")).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    ev = st_folium(fmap, height=560, use_container_width=True, key=f"map_{r.ilan_no}",
                   returned_objects=["last_clicked"])
    if ev and ev.get("last_clicked"):
        new = [round(ev["last_clicked"]["lat"], 6), round(ev["last_clicked"]["lng"], 6)]
        if new != click:
            st.session_state[f"click_{r.ilan_no}"] = new
            st.rerun()

point = st.session_state.get(f"click_{r.ilan_no}")
if pasted:
    nums = re.findall(r"-?\d+[.,]\d+", pasted)
    point = [float(nums[0].replace(",", ".")), float(nums[1].replace(",", "."))] if len(nums) >= 2 else None
inside = point and C.BBOX[1] <= point[0] <= C.BBOX[3] and C.BBOX[0] <= point[1] <= C.BBOX[2]
with a:
    if point:
        st.write(f"Selected: **{point[0]:.6f}, {point[1]:.6f}**" + ("" if inside else "  ⚠️ outside study area"))
    rec = dict(ilan_no=r.ilan_no, collector=who, saved_at=datetime.now().isoformat(timespec="seconds"))
    c1, c2, c3 = st.columns(3)
    if c1.button("✅ Exact", disabled=not inside, type="primary"):
        save(out, {**rec, "latitude": point[0], "longitude": point[1], "status": "exact"}); st.rerun()
    if c2.button("≈ Approx", disabled=not inside, help="Only the area is known (circle on the listing map)"):
        save(out, {**rec, "latitude": point[0], "longitude": point[1], "status": "approx"}); st.rerun()
    if c3.button("⏭ Skip"):
        save(out, {**rec, "latitude": "", "longitude": "", "status": "skip"}); st.rerun()
    st.caption(f"Saving to {out.relative_to(ROOT)}  ·  today {date.today()}")
