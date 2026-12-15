import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from autoinsight.data.loader import DatasetNotFoundError, load_datasets
from autoinsight.data.preprocessing import clean_listings
from autoinsight.data.standardize import (standardise_location, standardise_body_type, detect_price_unit, parse_number, split_brand_model,
                                          standardise_owner, standardise_schema)
from autoinsight.features.engineering import (FORBIDDEN_FEATURES, add_features, prepare_model_frame,
                                              select_feature_columns, add_analytics_columns)
from tests.fixtures import TempProject, synthetic_cardekho_v4, synthetic_v3_style


class ParsingTests(unittest.TestCase):
    def test_parse_number_units(self):
        s = pd.Series(["1,197 cc", "82 bhp @ 6000 rpm", "23.4 kmpl", None, "n/a"])
        out = parse_number(s)
        self.assertEqual(out.iloc[0], 1197); self.assertEqual(out.iloc[1], 82)
        self.assertAlmostEqual(out.iloc[2], 23.4); self.assertTrue(out.iloc[3:].isna().all())

    def test_owner_mapping(self):
        self.assertEqual(standardise_owner("First Owner"), 1); self.assertEqual(standardise_owner("Fourth & Above"), 4)
        self.assertEqual(standardise_owner("Test Drive Car"), 0); self.assertTrue(np.isnan(standardise_owner(None)))

    def test_brand_model_split(self):
        self.assertEqual(split_brand_model("Maruti Swift Dzire VDI"), ("Maruti", "Swift Dzire"))
        self.assertEqual(split_brand_model("Maruti Swift"), ("Maruti", "Swift"))
        self.assertEqual(split_brand_model("Maruti S PRESSO"), ("Maruti", "S PRESSO"))
        self.assertEqual(split_brand_model("Mahindra XUV 300 W8")[1], "XUV 300")
        self.assertEqual(split_brand_model("Hyundai i20 Sportz")[1], "i20")
        self.assertEqual(split_brand_model("Land Rover Evoque")[0], "land rover")

    def test_price_unit_detection(self):
        self.assertEqual(detect_price_unit(pd.Series([3.5, 4.2, 7.0]))[0], 1e5)
        self.assertEqual(detect_price_unit(pd.Series([350000, 420000]))[0], 1.0)
        self.assertEqual(detect_price_unit(pd.Series([3.5]), "inr")[0], 1.0)


class RealSchemaTests(unittest.TestCase):
    """Column layout of the Cars24 scrape (Car Name, Distance, Drive, Type, Location as RTO code)."""

    def test_rto_and_body_type(self):
        self.assertEqual(standardise_location("HR-26"), "Haryana")
        self.assertEqual(standardise_location("MH12"), "Maharashtra")
        self.assertEqual(standardise_location("Pune"), "Pune")
        self.assertIsNone(standardise_location(None))
        self.assertEqual(standardise_body_type("Lux_SUV"), "Luxury SUV")
        self.assertEqual(standardise_body_type("HatchBack"), "Hatchback")

    def test_cars24_layout_mapped(self):
        raw = pd.DataFrame({"Unnamed: 0": [0, 1], "Car Name": ["Maruti S PRESSO", "Tata Safari"], "Year": [2022.0, 2021.0],
                            "Distance": [3878, 96339], "Owner": [1, 2], "Fuel": ["PETROL", "DIESEL"],
                            "Location": ["HR-98", "TS-08"], "Drive": ["Manual", "Automatic"],
                            "Type": ["HatchBack", "SUV"], "Price": [514000, 1952000]})
        df, info = standardise_schema(raw, "cars24")
        self.assertEqual(df["transmission"].tolist(), ["Manual", "Automatic"])
        self.assertEqual(df["km_driven"].tolist(), [3878, 96339])
        self.assertEqual(df["location"].tolist(), ["Haryana", "Telangana"])
        self.assertEqual(df["body_type"].tolist(), ["Hatchback", "SUV"])
        self.assertEqual(df["brand"].tolist(), ["Maruti", "Tata"])


class LoaderTests(unittest.TestCase):
    def test_v4_schema_loaded_and_source_kept(self):
        p = TempProject()
        try:
            df, prov = load_datasets(p.cfg)
            self.assertEqual(set(df["source"]), {"cardekho"})
            self.assertIn("cars24", prov["unavailable"])
            self.assertFalse(prov["both_sources_integrated"])      # must not claim two sources
            self.assertTrue(df["engine_cc"].notna().any())
        finally:
            p.cleanup()

    def test_two_sources_and_lakh_detection(self):
        p = TempProject(with_cars24=True)
        try:
            df, prov = load_datasets(p.cfg)
            self.assertTrue(prov["both_sources_integrated"])
            c24 = df[df["source"] == "cars24"]
            self.assertGreater(c24["price_inr"].min(), 100000)       # lakh converted to rupees
            self.assertIn("lakh", prov["datasets"]["cars24"][0]["price_unit_applied"])
        finally:
            p.cleanup()

    def test_missing_files_raise(self):
        p = TempProject(with_cardekho=False)
        try:
            with self.assertRaises(DatasetNotFoundError):
                load_datasets(p.cfg)
        finally:
            p.cleanup()

    def test_missing_required_column(self):
        with self.assertRaises(ValueError):
            standardise_schema(pd.DataFrame({"foo": [1, 2]}), "x")


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.p = TempProject()
        raw, _ = load_datasets(self.p.cfg)
        self.raw = raw.drop(columns=["source_file"])
        self.clean, self.report = clean_listings(self.raw, self.p.cfg)

    def tearDown(self):
        self.p.cleanup()

    def test_duplicates_removed(self):
        self.assertGreaterEqual(self.report["duplicates_removed"], 5)
        self.assertEqual(self.report["rows_out"], len(self.clean))

    def test_missing_not_fabricated(self):
        self.assertGreater(self.clean["engine_cc"].isna().sum(), 0)   # gaps preserved, not filled

    def test_invalid_rows_dropped(self):
        bad = self.raw.copy()
        bad.loc[0, "year"] = 1900; bad.loc[1, "price_inr"] = 5; bad.loc[2, "km_driven"] = -10
        _, rep = clean_listings(bad, self.p.cfg)
        self.assertGreaterEqual(rep["dropped_invalid_year"], 1); self.assertGreaterEqual(rep["dropped_invalid_price"], 1)
        self.assertGreaterEqual(rep["dropped_invalid_km"], 1)

    def test_unique_ids_and_flags(self):
        self.assertTrue(self.clean["listing_id"].is_unique)
        self.assertIn("is_price_outlier", self.clean.columns)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.p = TempProject()
        raw, _ = load_datasets(self.p.cfg)
        self.clean, _ = clean_listings(raw.drop(columns=["source_file"]), self.p.cfg)

    def tearDown(self):
        self.p.cleanup()

    def test_vehicle_age(self):
        f = add_features(self.clean, 2026, ["Bmw"])
        self.assertTrue(((f["vehicle_age"] + f["year"]) == 2026).all())

    def test_no_target_leakage_in_features(self):
        f = add_analytics_columns(add_features(self.clean, 2026, ["Bmw"]), self.p.cfg)
        num, cat = select_feature_columns(f)
        self.assertFalse(set(num + cat) & FORBIDDEN_FEATURES)
        self.assertNotIn("price_segment", num + cat)

    def test_prepare_frame_fills_missing_columns(self):
        frame = prepare_model_frame(pd.DataFrame({"vehicle_age": [3]}), ["vehicle_age", "engine_cc"], ["brand"])
        self.assertEqual(list(frame.columns), ["vehicle_age", "engine_cc", "brand"])
        self.assertTrue(frame["engine_cc"].isna().all())


if __name__ == "__main__":
    unittest.main()
