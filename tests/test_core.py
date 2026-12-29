"""Fast checks of the rules that are easy to break.   Run:  python -m unittest discover tests"""
import re
import sys
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from src import features as F  # noqa: E402
from src import model_utils as M  # noqa: E402


class Parsing(unittest.TestCase):
    def test_turkish_numbers(self):
        for text, value in [("1.250.000 TL", 1250000), ("1.250,50", 1250.5), (1250, 1250)]:
            self.assertEqual(M.parse_tr_number(text), value)

    def test_categories(self):
        self.assertEqual(M.norm_category("Konut Alanı", C.IMAR_CLASSES, "Diğer"), "Konut")
        self.assertEqual(M.norm_category("", C.IMAR_CLASSES, "Diğer"), "Diğer")


class Prices(unittest.TestCase):
    def test_labels(self):
        rng = (0.7, 1.3)
        got = [M.price_label(r, rng) for r in (0.2, 0.6, 1.0, 1.4, 3.5)]
        self.assertEqual(got, ["Check data", "Underpriced", "Fair", "Overpriced", "Check data"])

    def test_fair_range_is_middle_half(self):
        r = pd.Series(np.linspace(0.5, 2, 101))
        lo, hi = M.fair_range(r, 0.5)
        self.assertAlmostEqual(r.between(lo, hi).mean(), 0.5, delta=0.02)

    def test_reposts(self):
        df = pd.DataFrame({"id": list("abcd"), "ilan_tarihi": ["2026-11-01", "2026-11-09", "2026-11-05", "2026-11-05"],
                           "m2": [500.0] * 4, "unit_tl_m2": [100.0, 100.0, 100.0, 120.0],
                           "x": [0, 10, 5000, 0], "y": [0, 0, 0, 0]})
        self.assertEqual(list(M.drop_reposts(df)["id"]), ["b", "c", "d"])  # newest kept; far or other price kept


    def test_corrections(self):
        df = pd.DataFrame({"ilan_no": ["1", "2", "3"], "m2": [100.0, 384.0, 50.0], "fiyat_tl": [1000.0, 990000.0, 500.0]})
        cor = pd.DataFrame({"ilan_no": ["1", "2"], "action": ["remove", "m2"], "value": [None, "284"]})
        got = M.drop_buildings(M.correct_areas(df, cor), cor)
        self.assertEqual(list(got["ilan_no"]), ["2", "3"])
        self.assertEqual(list(got["m2"]), [284, 50])
        self.assertAlmostEqual(got["unit_tl_m2"][0], 990000 / 284)
        self.assertEqual(len(M.correct_areas(df, cor.iloc[:0])), 3)  # no corrections file -> nothing changes


class Maps(unittest.TestCase):
    def test_distance_uses_features_outside_the_grid(self):
        tr = rasterio.transform.from_origin(0, 300, 30, 30)
        g = gpd.GeoDataFrame(geometry=[Point(-285, 285), Point(285, 15)], crs=C.CRS_PROJECTED)
        d = F.distance_raster(g, (10, 10), tr, 30)
        self.assertAlmostEqual(float(d[0, 0]), 300, delta=1)   # the outside point is nearer
        self.assertAlmostEqual(float(d[9, 9]), 0, delta=1)     # the inside point still counts

    def test_only_district_land_is_valued(self):
        for name, lat, lon, ok in [("town", 39.79, 32.803, True), ("other district", 39.86, 33.05, False),
                                   ("Mogan lake", 39.765, 32.795, False)]:
            self.assertEqual(F.is_valued(F.sample_stack([lon], [lat])), ok, name)


class PublicFiles(unittest.TestCase):
    def test_no_private_data_in_public_dataset(self):
        for f in C.PROCESSED.glob("*.csv"):
            text = f.read_text(encoding="utf-8-sig")
            self.assertNotIn("ilan_no", text.split("\n")[0], f.name)
            self.assertIsNone(re.search(r"https?://", text), f.name)

    def test_model_matches_dataset(self):
        b = M.load_bundle(1)
        n = len(M.prepare_training(pd.read_csv(C.PROCESSED / "regression_dataset.csv"))[0])
        self.assertEqual(b["n_train"], n)
        self.assertEqual(b["features"], M.feature_names())


if __name__ == "__main__":
    unittest.main()
