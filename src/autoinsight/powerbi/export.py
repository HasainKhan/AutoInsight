"""Power BI-ready CSV star schema + model-performance tables.

Tables (all in data/powerbi/):
  fact_listings, dim_brand, dim_fuel, dim_source, dim_year, dim_location,
  model_metrics, predictions_test, feature_importance, depreciation_by_age,
  brand_retention, price_segments
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..eda import market as mk


def export_powerbi(df: pd.DataFrame, out_dir: Path, comparison: Optional[pd.DataFrame] = None,
                   predictions: Optional[pd.DataFrame] = None, importance: Optional[pd.DataFrame] = None,
                   premium_brands=None) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    premium = {p.lower() for p in (premium_brands or [])}
    written: Dict[str, int] = {}

    def w(name: str, frame: pd.DataFrame):
        frame.to_csv(out_dir / f"{name}.csv", index=False)
        written[name] = int(len(frame))

    dim_brand = pd.DataFrame({"brand": sorted(df["brand"].dropna().unique())})
    dim_brand.insert(0, "brand_id", np.arange(1, len(dim_brand) + 1))
    dim_brand["is_premium_brand"] = dim_brand["brand"].str.lower().isin(premium).astype(int)
    dim_fuel = pd.DataFrame({"fuel_type": sorted(df["fuel_type"].dropna().unique())})
    dim_fuel.insert(0, "fuel_id", np.arange(1, len(dim_fuel) + 1))
    dim_source = pd.DataFrame({"source": sorted(df["source"].dropna().unique())})
    dim_source.insert(0, "source_id", np.arange(1, len(dim_source) + 1))
    years = sorted(df["year"].dropna().astype(int).unique())
    dim_year = pd.DataFrame({"year": years})
    dim_year["decade"] = (dim_year["year"] // 10 * 10).astype(str) + "s"
    locs = sorted(df["location"].dropna().unique())
    dim_location = pd.DataFrame({"location_id": np.arange(1, len(locs) + 1), "location": locs})

    fact = df.copy()
    fact = fact.merge(dim_brand[["brand", "brand_id"]], on="brand", how="left")
    fact = fact.merge(dim_fuel, on="fuel_type", how="left")
    fact = fact.merge(dim_source, on="source", how="left")
    fact = fact.merge(dim_location, on="location", how="left")
    fact["year"] = fact["year"].astype("Int64")
    for c in ("is_price_outlier", "is_km_outlier"):
        fact[c] = fact[c].astype(int)
    keep = ["listing_id", "brand_id", "fuel_id", "source_id", "location_id", "year", "brand", "model", "fuel_type",
            "transmission", "body_type", "owner", "seller_type", "location", "source", "price_inr", "km_driven", "vehicle_age",
            "km_per_year", "mileage_kmpl", "engine_cc", "max_power_bhp", "seats", "price_segment", "age_bucket",
            "km_bucket", "is_price_outlier", "is_km_outlier", "is_premium_brand"]
    w("fact_listings", fact[[c for c in keep if c in fact.columns]])
    w("dim_brand", dim_brand); w("dim_fuel", dim_fuel); w("dim_source", dim_source)
    w("dim_year", dim_year); w("dim_location", dim_location)
    w("depreciation_by_age", mk.depreciation_by_age(df))
    w("brand_retention", mk.brand_retention(df))
    w("price_segments", mk.segment_table(df))
    if comparison is not None:
        c = comparison.copy()
        c["best_params"] = c["best_params"].astype(str)
        w("model_metrics", c)
    if predictions is not None:
        w("predictions_test", predictions)
    if importance is not None:
        w("feature_importance", importance)
    return {"output_dir": str(out_dir), "tables": written}
