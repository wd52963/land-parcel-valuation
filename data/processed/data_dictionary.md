# Data dictionary

Study area: **Gölbaşı, Ankara**, listings collected 2026-12-08 → 2026-12-12. Remote-sensing features are focal means within 150 m of each point; all layers are resampled to a 30 m grid in EPSG:32636.

| Column | Unit | Description | Source | Date | Resolution |
|---|---|---|---|---|---|
| id | - | Anonymous listing id (İlan No kept only in the private appendix) | - | - | point |
| ilan_no | - | İlan No (PRIVATE file only) | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| ilan_tarihi | date | Listing (posting) date, İlan Tarihi; values 30.09.2026 – 10.12.2026 | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| latitude, longitude | decimal degrees (EPSG:4326) | Parcel centroid, located manually on a satellite map: TKGM Parsel Sorgu when Ada/Parsel was given, otherwise the listing's location map (a few are approximate, see report) | TKGM / listing map | recorded 2026-12-08 → 2026-12-12 | point |
| x, y | m (EPSG:32636) | Projected coordinates | computed | - | point |
| unit_tl_m2 | TL/m² | LABEL = fiyat_tl / m2 | computed | - | point |
| fiyat_tl | TL | Asking price | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| m2 | m² | Parcel area; model uses log_area = ln(m2) | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| emsal | ratio | KAKS / Emsal (floor-area ratio), NaN if not stated (stated in 2 of 300) | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| gabari | m | Gabari (max building height), NaN if not stated (stated in 30 of 300) | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| imar_durumu | category | Zoning status: Konut, Ticari, Ticari + Konut, Villa, Sanayi, Turizm, Tarla, Bağ & Bahçe, Depo & Antrepo, Diğer | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| tapu_durumu | category | Title-deed status: Müstakil Parsel, Hisseli Tapu, Kat İrtifakı, Tahsis Tapu, Zilliyet, Belirtilmemiş | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| kimden | category | Seller type: Sahibinden, Emlak Ofisinden, İnşaat Firmasından, Bankadan | listing site | recorded 2026-12-08 → 2026-12-12 | point |
| ndvi | index (-1..1) | Sentinel-2 SR Harmonized cloud-masked composite (B8,B4); focal mean | Google Earth Engine | 2026-06-01 → 2026-11-30 median | 10 m → 30 m grid |
| ndbi | index (-1..1) | Sentinel-2 SR (B11,B8); focal mean | Google Earth Engine | 2026-06-01 → 2026-11-30 median | 20 m → 30 m grid |
| mndwi | index (-1..1) | Sentinel-2 SR (B3,B11); focal mean | Google Earth Engine | 2026-06-01 → 2026-11-30 median | 20 m → 30 m grid |
| viirs | nW/cm²/sr | NOAA VIIRS DNB monthly VCMSLCFG, median; focal mean | Google Earth Engine | last 12 months available at export (printed in GEE console, e.g. 2025-11 → 2026-10) | ~463 m |
| elevation | m | SRTM GL1 v3 (USGS/SRTMGL1_003); focal mean | Google Earth Engine | 2000 (Feb) | 30 m |
| slope | degrees | ee.Terrain.slope(SRTM); focal mean | Google Earth Engine | 2000 (Feb) | 30 m |
| builtup_share | fraction 0..1 | ESA WorldCover v200 class 50 share within radius | Google Earth Engine | 2021 | 10 m → 30 m |
| built_change | m² built / 100 m cell | JRC GHSL P2023A GHS_BUILT_S 2020 − 2000; focal mean | Google Earth Engine | 2000 → 2020 | 100 m |
| landcover | class code | ESA WorldCover v200 class at point | Google Earth Engine | 2021 | 10 m → 30 m |
| dist_center | m | Euclidean distance to district centre (config.CITY_CENTRE) | computed | - | 30 m grid |
| dist_main_road | m | OSM highway=motorway/trunk/primary/secondary (Overpass) | OpenStreetMap | 2026-12-12 | vector → 30 m |
| dist_transport | m | OSM bus_stop / public_transport / railway station / tram / metro | OpenStreetMap | 2026-12-12 | vector → 30 m |
| dist_school | m | OSM amenity=school/college/university/kindergarten | OpenStreetMap | 2026-12-12 | vector → 30 m |
| dist_hospital | m | OSM amenity=hospital/clinic | OpenStreetMap | 2026-12-12 | vector → 30 m |
| dist_park | m | OSM leisure=park/garden/playground | OpenStreetMap | 2026-12-12 | vector → 30 m |
| dist_water | m | OSM natural=water/coastline, waterway=river/stream/canal | OpenStreetMap | 2026-12-12 | vector → 30 m |

Shapefile field names are truncated to 10 characters (e.g. `dist_trans` = `dist_transport`).