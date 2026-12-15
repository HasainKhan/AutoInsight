import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autoinsight.pipeline import run_pipeline
from autoinsight.models.predict import PricePredictor
from tests.fixtures import TempProject


class EndToEnd(unittest.TestCase):
    def test_full_pipeline_single_source(self):
        p = TempProject()
        try:
            s = run_pipeline(p.cfg)
            self.assertIn("limitation", s)                       # honest single-source reporting
            res = Path(p.cfg["abs_paths"]["results_dir"])
            for f in ["model_comparison.csv", "metrics.json", "feature_importance.csv", "data_provenance.json",
                      "cleaning_report.json", "pipeline_summary.json"]:
                self.assertTrue((res / f).exists(), f)
            self.assertGreater(len(list((res / "figures").glob("eda_*.png"))), 5)
            self.assertTrue(PricePredictor(p.cfg).predict(
                {"brand": "Toyota", "model": "Innova", "year": 2018, "km_driven": 60000,
                 "fuel_type": "Diesel", "transmission": "Manual", "owner": 1})["ok"])
        finally:
            p.cleanup()

    def test_full_pipeline_two_sources(self):
        p = TempProject(with_cars24=True)
        try:
            s = run_pipeline(p.cfg, skip_eda=True)
            self.assertNotIn("limitation", s)
            self.assertEqual(s["provenance"]["sources_integrated"], ["cardekho", "cars24"])
        finally:
            p.cleanup()


if __name__ == "__main__":
    unittest.main()
