"""STEP 1 - Download OpenStreetMap layers ONCE (data-preparation time) and store them
locally in data/layers/osm_layers.gpkg. The web app never calls Overpass.

Usage:  python src/step1_osm_layers.py
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

import geopandas as gpd
import requests

try:  # use the OS certificate store (fixes SSL errors behind proxies / on Windows)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass
from shapely.geometry import LineString, Point, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from src import features as F  # noqa: E402

OVERPASS = ["https://overpass-api.de/api/interpreter",  # main server, then a public mirror
            "https://overpass.private.coffee/api/interpreter"]
QUERIES = {
    "main_road": 'way["highway"~"^(motorway|trunk|primary|secondary)(_link)?$"]',
    "transport": ['node["highway"="bus_stop"]', 'node["public_transport"~"platform|stop_position|station"]',
                  'node["railway"~"station|halt|tram_stop|subway_entrance"]'],
    "school": ['nwr["amenity"~"^(school|college|university|kindergarten)$"]'],
    "hospital": ['nwr["amenity"~"^(hospital|clinic)$"]'],
    "park": ['nwr["leisure"~"^(park|garden|playground)$"]'],
    "water": ['nwr["natural"~"^(water|coastline)$"]', 'way["waterway"~"^(river|stream|canal)$"]'],
}


# only what describes the type of feature is stored: no phone numbers, e-mails, addresses or operators
KEEP_TAGS = ("amenity", "healthcare", "highway", "railway", "public_transport", "leisure", "natural", "water", "waterway", "name")

def overpass(parts, bbox):
    s, w, n, e = bbox[1], bbox[0], bbox[3], bbox[2]
    parts = [parts] if isinstance(parts, str) else parts
    body = "".join(f"{p}({s},{w},{n},{e});" for p in parts)
    q = f"[out:json][timeout:180];({body});out geom;"
    for attempt in range(6):
        r = requests.post(OVERPASS[attempt % 2], data={"data": q}, timeout=240,
                          headers={"User-Agent": "python-requests (land valuation script)"})
        if r.status_code == 200:
            try:
                return r.json()["elements"]
            except ValueError:  # server busy -> HTML/empty answer instead of JSON
                pass
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    raise RuntimeError("Overpass servers busy - run this step again in a few minutes")


def to_geom(el):
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if el["type"] == "way" and "geometry" in el:
        pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
        if len(pts) >= 4 and pts[0] == pts[-1]:
            return Polygon(pts)
        return LineString(pts) if len(pts) >= 2 else None
    if el["type"] == "relation":
        lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                 for m in el.get("members", []) if m.get("geometry") and len(m["geometry"]) >= 2]
        from shapely.ops import unary_union
        return unary_union(lines) if lines else None
    return None


def save_district():
    """District boundary (admin_level=6) -> data/layers/district.geojson, used to clip the value maps."""
    from shapely.ops import polygonize, unary_union
    els = overpass(f'relation["boundary"="administrative"]["admin_level"="6"]["name"="{C.DISTRICT_NAME}"]', C.BBOX)
    if len(els) != 1:
        raise RuntimeError(f"Expected one OSM district named {C.DISTRICT_NAME}, found {len(els)}")
    lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in els[0]["members"]
             if m["type"] == "way" and m.get("role") in ("outer", "") and len(m.get("geometry", [])) >= 2]
    poly = unary_union(list(polygonize(unary_union(lines))))
    if poly.is_empty:
        raise RuntimeError("The OSM district boundary is not closed")
    gpd.GeoDataFrame([{"osm_id": f"relation/{els[0]['id']}", "name": C.DISTRICT_NAME,
                       "source": "OpenStreetMap contributors (ODbL)", "download_date": date.today().isoformat()}],
                     geometry=[poly], crs=4326).to_file(C.DISTRICT, driver="GeoJSON")
    print("saved", C.DISTRICT)


def main():
    # margin per layer, so that the nearest feature outside the study area still counts
    boxes = {k: F.osm_box(k) for k in QUERIES}
    meta = {"source": "OpenStreetMap contributors via Overpass API (ODbL)",
            "download_date": date.today().isoformat(), "bbox": boxes, "layers": {}}
    tmp = C.OSM_GPKG.with_suffix(".part.gpkg")  # write here, replace the old file only when all layers are in
    if tmp.exists():
        tmp.unlink()
    for name, q in QUERIES.items():
        els = overpass(q, boxes[name])
        rows = [{"osm_id": f"{e['type']}/{e['id']}", "tag": json.dumps({k: v for k, v in e.get("tags", {}).items() if k in KEEP_TAGS}, ensure_ascii=False),
                 "geometry": to_geom(e)} for e in els]
        rows = [r for r in rows if r["geometry"] is not None]
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(C.CRS_PROJECTED)
        gdf.to_file(tmp, layer=name, driver="GPKG")
        meta["layers"][name] = len(gdf)
        print(f"{name:10s} {len(gdf):6d} features")
        time.sleep(3)
    tmp.replace(C.OSM_GPKG)
    (C.LAYERS / "osm_metadata.json").write_text(json.dumps(meta, indent=2))
    print("saved", C.OSM_GPKG)
    save_district()


if __name__ == "__main__":
    main()
