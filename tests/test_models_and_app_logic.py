import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from autoinsight.data.loader import load_datasets
from autoinsight.data.preprocessing import clean_listings
from autoinsight.eda import market as mk
from autoinsight.explain import shap_explain as sx
from autoinsight.features.engineering import add_analytics_columns, add_features
from autoinsight.models import train as tr
from autoinsight.models.predict import ModelNotTrainedError, PricePredictor, find_comparables
from autoinsight.models.validation import validate_input
from autoinsight.evaluation.metrics import regression_metrics
from autoinsight.powerbi.export import export_powerbi
from tests.fixtures import TempProject


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = TempProject()
        raw, _ = load_datasets(cls.p.cfg)
        cls.clean, _ = clean_listings(raw.drop(columns=["source_file"]), cls.p.cfg)
        cls.res = tr.train_and_compare(cls.clean, cls.p.cfg, save=True)

    @classmethod
    def tearDownClass(cls):
        cls.p.cleanup()


class MetricsTests(unittest.TestCase):
    def test_metrics_known_values(self):
        m = regression_metrics([100, 200], [110, 180])
        self.assertAlmostEqual(m["mae"], 15); self.assertAlmostEqual(m["rmse"], np.sqrt(250))
        self.assertAlmostEqual(m["mape_pct"], 10.0)


class TrainingTests(Base):
    def test_models_compared(self):
        names = set(self.res["comparison"]["model"])
        self.assertTrue({"Linear Regression", "Decision Tree", "Random Forest"} <= names)
        for col in ["test_mae", "test_rmse", "test_r2", "test_mape_pct", "cv_rmse_mean"]:
            self.assertTrue(np.isfinite(self.res["comparison"][col]).all())

    def test_selection_uses_cv_not_test(self):
        comp = self.res["comparison"]
        self.assertEqual(self.res["best_name"], comp.sort_values("cv_rmse_mean").iloc[0]["model"])

    def test_no_train_test_overlap(self):
        self.assertEqual(len(set(self.res["X_train"].index) & set(self.res["X_test"].index)), 0)
        self.assertEqual(len(self.res["X_train"]) + len(self.res["X_test"]), len(self.clean))

    def test_persistence_roundtrip(self):
        mdir = Path(self.p.cfg["abs_paths"]["models_dir"])
        self.assertTrue((mdir / "best_model.joblib").exists() and (mdir / "metadata.json").exists())
        loaded = joblib.load(mdir / "best_model.joblib")
        np.testing.assert_allclose(loaded.predict(self.res["X_test"]),
                                   self.res["models"][self.res["best_name"]].predict(self.res["X_test"]))

    def test_reproducible(self):
        r2 = tr.train_and_compare(self.clean, self.p.cfg, save=False, only=["Linear Regression"])
        a = self.res["comparison"].set_index("model").loc["Linear Regression", "test_mae"]
        self.assertAlmostEqual(a, r2["comparison"].iloc[0]["test_mae"], places=4)

    def test_resume_reuses_checkpoints(self):
        a = tr.train_and_compare(self.clean, self.p.cfg, save=False, only=["Decision Tree"], resume=True)
        ck = Path(self.p.cfg["abs_paths"]["models_dir"]) / "_checkpoints" / "decision_tree.joblib"
        self.assertTrue(ck.exists())
        b = tr.train_and_compare(self.clean, self.p.cfg, save=False, only=["Decision Tree"], resume=True)
        self.assertEqual(a["comparison"].iloc[0]["test_mae"], b["comparison"].iloc[0]["test_mae"])

    def test_model_beats_trivial_baseline_on_learnable_fixture(self):
        base = np.abs(self.res["y_test"] - self.res["y_train"].mean()).mean()
        self.assertLess(self.res["comparison"]["test_mae"].min(), base)


class PredictionTests(Base):
    GOOD = {"brand": "Maruti", "model": "Swift", "year": 2019, "km_driven": 40000, "fuel_type": "Petrol",
            "transmission": "Manual", "owner": 1, "engine_cc": 1197, "max_power_bhp": 82}

    def test_training_prediction_consistency(self):
        pred = PricePredictor(self.p.cfg)
        out = pred.predict(self.GOOD)
        self.assertTrue(out["ok"]); self.assertGreater(out["predicted_price_inr"], 0)
        # identical row run through the TRAINING-time code path must give the same number
        row = pd.DataFrame([{**out["clean_input"], "source": None}])
        feats = add_features(row, self.p.cfg["reference_year"], self.p.cfg["premium_brands"])
        from autoinsight.features.engineering import prepare_model_frame
        frame = prepare_model_frame(feats, pred.metadata["numeric_features"], pred.metadata["categorical_features"])
        best = self.res["models"][self.res["best_name"]]
        self.assertAlmostEqual(float(best.predict(frame)[0]), out["predicted_price_inr"], places=2)

    def test_missing_optional_values_handled(self):
        inp = {k: v for k, v in self.GOOD.items() if k not in ("engine_cc", "max_power_bhp")}
        out = PricePredictor(self.p.cfg).predict(inp)
        self.assertTrue(out["ok"]); self.assertTrue(np.isfinite(out["predicted_price_inr"]))

    def test_invalid_inputs_rejected(self):
        pred = PricePredictor(self.p.cfg)
        for bad in [{**self.GOOD, "year": 1850}, {**self.GOOD, "km_driven": -5}, {**self.GOOD, "brand": ""},
                    {**self.GOOD, "km_driven": "abc"}, {**self.GOOD, "fuel_type": None}, {**self.GOOD, "year": 2099}]:
            out = pred.predict(bad)
            self.assertFalse(out["ok"], bad); self.assertTrue(out["errors"])

    def test_unseen_brand_warns(self):
        out = PricePredictor(self.p.cfg).predict({**self.GOOD, "brand": "Zzzmotors", "model": "Q"})
        self.assertTrue(out["ok"]); self.assertTrue(any("not in the training data" in w for w in out["warnings"]))

    def test_extrapolation_warning(self):
        out = PricePredictor(self.p.cfg).predict({**self.GOOD, "year": 1996})
        self.assertTrue(any("outside the training range" in w for w in out["warnings"]))

    def test_model_not_trained_error(self):
        p2 = TempProject()
        try:
            with self.assertRaises(ModelNotTrainedError):
                PricePredictor(p2.cfg)
        finally:
            p2.cleanup()

    def test_comparables(self):
        full = add_features(self.clean, 2026, [])
        comp = find_comparables(full, {"brand": "Maruti", "model": "Swift", "year": 2019, "km_driven": 40000}, 2026, k=5)
        self.assertLessEqual(len(comp), 5); self.assertTrue((comp["brand"] == "Maruti").all())


class ExplainTests(Base):
    def test_permutation_importance(self):
        imp = sx.permutation_feature_importance(self.res["models"][self.res["best_name"]],
                                                self.res["X_test"], self.res["y_test"], n_repeats=2)
        self.assertEqual(set(imp["feature"]), set(self.res["X_test"].columns))

    def test_group_names(self):
        g = sx.group_feature_names(["num__vehicle_age", "cat__brand_Maruti", "cat__car_model_Maruti Swift"],
                                   ["vehicle_age", "brand", "car_model"])
        self.assertEqual(g, ["vehicle_age", "brand", "car_model"])

    @unittest.skipUnless(sx.HAS_SHAP, "shap not installed")
    def test_shap_explain_one(self):
        best = self.res["models"][self.res["best_name"]]
        meta = self.res["metadata"]
        ex = sx.ShapExplainer(best, self.res["X_train"].head(30), meta["numeric_features"], meta["categorical_features"])
        c = ex.explain_one(self.res["X_test"].head(1))
        self.assertIn("vehicle_age", set(c["feature"]) | set(meta["numeric_features"]))


class MarketAndExportTests(Base):
    def setUp(self):
        self.full = add_analytics_columns(add_features(self.clean, 2026, self.p.cfg["premium_brands"]), self.p.cfg)

    def test_market_tables(self):
        ov = mk.market_overview(self.full)
        self.assertEqual(ov["total_listings"], len(self.full))
        self.assertAlmostEqual(mk.brand_summary(self.full)["listing_share_pct"].sum(), 100.0, places=5)
        self.assertGreater(len(mk.depreciation_by_age(self.full)), 3)
        self.assertEqual(mk.listing_date_trend(self.full).shape[0], 0)   # no listing dates -> no invented trend

    def test_powerbi_export_integrity(self):
        out = Path(self.p.cfg["abs_paths"]["powerbi_dir"])
        info = export_powerbi(self.full, out, self.res["comparison"], self.res["predictions"],
                              sx.permutation_feature_importance(self.res["models"][self.res["best_name"]],
                                                                self.res["X_test"], self.res["y_test"], n_repeats=2),
                              self.p.cfg["premium_brands"])
        for t in ["fact_listings", "dim_brand", "dim_fuel", "dim_source", "dim_year", "model_metrics",
                  "predictions_test", "feature_importance", "depreciation_by_age"]:
            self.assertTrue((out / f"{t}.csv").exists(), t)
        fact = pd.read_csv(out / "fact_listings.csv"); dim = pd.read_csv(out / "dim_brand.csv")
        self.assertTrue(fact["brand_id"].isin(dim["brand_id"]).all())        # referential integrity
        self.assertEqual(len(fact), len(self.full))
        self.assertEqual(info["tables"]["fact_listings"], len(self.full))


if __name__ == "__main__":
    unittest.main()
