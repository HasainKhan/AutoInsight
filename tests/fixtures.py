"""TEST FIXTURES ONLY.

The data generated here is SYNTHETIC and exists solely so that unit/integration tests can run
without the real datasets. It must never be used for analysis, results, the report or the dashboard.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from autoinsight.config import load_config

BRANDS = {"Maruti": (400000, ["Swift", "Baleno", "Alto"]), "Hyundai": (600000, ["i20", "Creta", "Verna"]),
          "Honda": (700000, ["City", "Amaze"]), "Toyota": (1200000, ["Innova", "Fortuner"]),
          "Bmw": (3000000, ["X1", "3 Series"]), "Tata": (500000, ["Nexon", "Tiago"])}


def synthetic_cardekho_v4(n=500, seed=0):
    """Mimics the CarDekho 'v4' column layout (Make, Model, Price, Year, Kilometer, ...)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        brand = rng.choice(list(BRANDS))
        base, models = BRANDS[brand]
        model = rng.choice(models)
        year = int(rng.integers(2008, 2024))
        km = int(rng.integers(5000, 160000))
        fuel = rng.choice(["Petrol", "Diesel", "CNG"], p=[0.6, 0.35, 0.05])
        age = 2026 - year
        price = base * np.exp(-0.11 * age) * (1 - km / 800000) * (1.1 if fuel == "Diesel" else 1.0) * rng.normal(1, 0.08)
        rows.append({
            "Make": brand, "Model": model, "Price": int(price), "Year": year, "Kilometer": km, "Fuel Type": fuel,
            "Transmission": rng.choice(["Manual", "Automatic"], p=[0.75, 0.25]),
            "Location": rng.choice(["Mumbai", "Delhi", "Pune", "Chennai"]),
            "Owner": rng.choice(["First", "Second", "Third"], p=[0.7, 0.25, 0.05]),
            "Seller Type": rng.choice(["Individual", "Corporate"]),
            "Engine": f"{int(rng.choice([998, 1197, 1498, 1998]))} cc",
            "Max Power": f"{int(rng.integers(60, 180))} bhp @ 6000 rpm",
            "Seating Capacity": int(rng.choice([5, 7])),
        })
    df = pd.DataFrame(rows)
    df.loc[df.sample(frac=0.05, random_state=1).index, "Engine"] = np.nan   # real-world style gaps
    df.loc[df.sample(frac=0.03, random_state=2).index, "Max Power"] = np.nan
    return pd.concat([df, df.head(5)], ignore_index=True)                    # 5 exact duplicates


def synthetic_v3_style(n=150, seed=3):
    """Mimics an older layout: name, year, selling_price (LAKH), km_driven, fuel, ..."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        brand = rng.choice(["Maruti", "Hyundai", "Honda"])
        model = rng.choice(["Swift", "i20", "City"])
        year = int(rng.integers(2010, 2022))
        rows.append({"name": f"{brand} {model} VDI", "year": year,
                     "selling_price": round(float(rng.uniform(1.5, 9.0)), 2),
                     "km_driven": int(rng.integers(10000, 120000)), "fuel": "Diesel",
                     "seller_type": "Individual", "transmission": "Manual", "owner": "First Owner",
                     "mileage": "21.4 kmpl", "engine": "1248 CC", "max_power": "74 bhp", "seats": 5})
    return pd.DataFrame(rows)


class TempProject:
    """A throw-away project directory with config overrides suitable for fast tests."""

    def __init__(self, with_cardekho=True, with_cars24=False):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for d in ["data/raw/cardekho", "data/raw/cars24"]:
            (self.root / d).mkdir(parents=True)
        if with_cardekho:
            synthetic_cardekho_v4().to_csv(self.root / "data/raw/cardekho/test_cardekho.csv", index=False)
        if with_cars24:
            synthetic_v3_style().to_csv(self.root / "data/raw/cars24/test_cars24.csv", index=False)
        self.cfg = load_config(overrides={"datasets": {"cardekho": {"file": None}, "cars24": {"file": None}},
                                          "model": {"search_iterations": 2, "cv_folds": 2, "n_jobs": 1,
                                                    "min_category_frequency": 3},
                                          "explain": {"background_rows": 30, "shap_sample_rows": 40}},
                               base_dir=self.root)

    def cleanup(self):
        self._tmp.cleanup()
