"""STEP 3 - Listings -> value_points layer + spatial regression dataset.

Input : data/private/listings.csv (manually collected; contains İlan No + URL -> PRIVATE)
Output: PRIVATE  data/private/value_points_private.csv, regression_dataset_private.csv (with ilan_no, url)
        PUBLIC   data/processed/value_points.{csv,geojson,gpkg,shp}, regression_dataset.csv
                 (anonymous id instead of ilan_no, no URL), data_dictionary.md
Usage:  python src/step3_build_dataset.py
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402
from src import model_utils as M  # noqa: E402

PUBLIC_POINT_COLS = ["id", "latitude", "longitude", "ilan_tarihi", "imar_durumu", "m2", "fiyat_tl",
                     "unit_tl_m2", "emsal", "gabari", "tapu_durumu", "kimden"]

REG_COLS = ["latitude", "longitude", "x", "y", "unit_tl_m2", "m2", "emsal", "gabari",
            "imar_durumu", "tapu_durumu", "kimden"] + C.STACK_BANDS


def main():
    raw = M.load_raw_listings()
    cor = M.load_corrections()
    df = M.correct_areas(M.clean_listings(raw), cor)
    errs = M.validate_listings(df)
    if errs:
        print("VALIDATION PROBLEMS (fix in listings.csv):\n  " + "\n  ".join(errs[:50]))
        df = df.dropna(subset=["latitude", "longitude", "unit_tl_m2"])
    n0 = len(df)
    df = df.drop_duplicates(subset=["ilan_no"]).reset_index(drop=True)
    print(f"{len(df)} listings ({n0 - len(df)} duplicates removed)")
    df.insert(0, "id", [f"P{i + 1:04d}" for i in range(len(df))])

    # DEMO flag handling
    if df["ilan_no"].astype(str).str.startswith("DEMO").all():
        C.DEMO_FLAG.write_text("synthetic demo data")
    elif C.DEMO_FLAG.exists():
        C.DEMO_FLAG.unlink()

    feats = F.sample_stack(df["longitude"].values, df["latitude"].values)
    ds = pd.concat([df, feats], axis=1)
    bad = ds[F.C.STACK_BANDS].isna().all(axis=1)
    if bad.any():
        print(f"! {bad.sum()} listings fall outside the feature stack and are dropped")
        ds = ds[~bad].reset_index(drop=True)
    n1 = len(ds)
    ds = M.drop_reposts(ds)  # ids stay as assigned, so they still match the private appendix
    n2 = len(ds)
    ds = M.drop_buildings(ds, cor)  # after the reposts, so a second advert of a removed parcel does not come back
    print(f"{n1 - n2} reposted adverts and {n2 - len(ds)} listings with a building removed, {len(ds)} parcels left")

    # ---------------- private (keeps ilan_no + url) ----------------
    priv_cols = ["id", "ilan_no", "ilan_tarihi", "url"] + [c for c in PUBLIC_POINT_COLS if c not in
                                                           ("id", "ilan_tarihi")]
    ds[priv_cols].to_csv(C.DATA / "private" / "value_points_private.csv", index=False, encoding="utf-8-sig")
    ds[["ilan_no"] + REG_COLS].to_csv(C.DATA / "private" / "regression_dataset_private.csv", index=False,
                                      encoding="utf-8-sig")

    write_public(ds)


def write_public(ds):
    """Public files: anonymous id, no İlan No, no URL."""
    ds[PUBLIC_POINT_COLS].to_csv(C.PROCESSED / "value_points.csv", index=False, encoding="utf-8-sig")
    gdf = gpd.GeoDataFrame(ds[PUBLIC_POINT_COLS + ["x", "y"] + C.STACK_BANDS],
                           geometry=gpd.points_from_xy(ds.longitude, ds.latitude), crs=4326)
    gdf.to_file(C.PROCESSED / "value_points.geojson", driver="GeoJSON")
    gdf.to_file(C.PROCESSED / "value_points.gpkg", layer="value_points", driver="GPKG")
    shp = gdf.copy()
    shp.columns = [c[:10] for c in shp.columns]  # shapefile 10-char limit (see data_dictionary)
    (C.PROCESSED / "shp").mkdir(exist_ok=True)
    shp.to_file(C.PROCESSED / "shp" / "value_points.shp", encoding="utf-8")
    ds[["id"] + REG_COLS].to_csv(C.PROCESSED / "regression_dataset.csv", index=False, encoding="utf-8-sig")
    write_dictionary()
    print("Saved value_points (csv/geojson/gpkg/shp) + regression_dataset.csv")
    print(ds["unit_tl_m2"].describe().round(0).to_string())


def write_dictionary():
    reg = pd.read_csv(C.PROCESSED / "regression_dataset.csv")
    vp = pd.read_csv(C.PROCESSED / "value_points.csv")
    n, n_emsal, n_gabari = len(reg), int(reg["emsal"].notna().sum()), int(reg["gabari"].notna().sum())
    d = pd.to_datetime(vp["ilan_tarihi"], errors="coerce")
    rows = [
        ("id", "-", "Anonymous listing id (İlan No kept only in the private appendix)", "-"),
        ("ilan_no", "-", "İlan No (PRIVATE file only)", "listing site"),
        ("ilan_tarihi", "date", f"Listing (posting) date, İlan Tarihi; values {d.min():%d.%m.%Y} – {d.max():%d.%m.%Y}",
         "listing site"),
        ("latitude, longitude", "decimal degrees (EPSG:4326)",
         "Parcel centroid, located manually on a satellite map: TKGM Parsel Sorgu when Ada/Parsel was given, "
         "otherwise the listing's location map (a few are approximate, see report)", "TKGM / listing map"),
        ("x, y", f"m ({C.CRS_PROJECTED})", "Projected coordinates", "computed"),
        ("unit_tl_m2", "TL/m²", "LABEL = fiyat_tl / m2", "computed"),
        ("fiyat_tl", "TL", "Asking price", "listing site"),
        ("m2", "m²", "Parcel area; model uses log_area = ln(m2)", "listing site"),
        ("emsal", "ratio", f"KAKS / Emsal (floor-area ratio), NaN if not stated (stated in {n_emsal} of {n})",
         "listing site"),
        ("gabari", "m", f"Gabari (max building height), NaN if not stated (stated in {n_gabari} of {n})",
         "listing site"),
        ("imar_durumu", "category", "Zoning status: " + ", ".join(C.IMAR_CLASSES), "listing site"),
        ("tapu_durumu", "category", "Title-deed status: " + ", ".join(C.TAPU_CLASSES), "listing site"),
        ("kimden", "category", "Seller type: " + ", ".join(C.KIMDEN_CLASSES), "listing site"),
    ]
    lines = ["# Data dictionary", "", f"Study area: **{C.STUDY_AREA_NAME}**, listings collected "
             f"{C.LISTING_COLLECTION_PERIOD[0]} → {C.LISTING_COLLECTION_PERIOD[1]}. "
             f"Remote-sensing features are focal means within {C.FOCAL_RADIUS_M} m of each point; "
             f"all layers are resampled to a {C.GRID_RES_M} m grid in {C.CRS_PROJECTED}.", "",
             "| Column | Unit | Description | Source | Date | Resolution |", "|---|---|---|---|---|---|"]
    per = f"{C.LISTING_COLLECTION_PERIOD[0]} → {C.LISTING_COLLECTION_PERIOD[1]}"
    lines += [f"| {a} | {b} | {c} | {src} | {('recorded ' + per) if src != 'computed' and src != '-' else '-'} | point |"
              for a, b, c, src in rows]
    src_of = lambda k: "computed" if k == "dist_center" else ("OpenStreetMap" if k.startswith("dist_") else "Google Earth Engine")
    lines += [f"| {k} | {u} | {s} | {src_of(k)} | {d} | {r} |" for k, (u, s, d, r) in F.FEATURE_DOCS.items()]
    lines += ["", "Shapefile field names are truncated to 10 characters (e.g. `dist_trans` = `dist_transport`)."]
    (C.PROCESSED / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
