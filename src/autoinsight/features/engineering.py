"""Feature engineering shared by training AND prediction (single source of truth).

Anything derived from the target (price) is deliberately excluded from model
features to prevent leakage; price-based columns (segments) are analytics-only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

NUMERIC_CANDIDATES = [
    "vehicle_age", "km_driven", "km_per_year", "owner", "mileage_kmpl", "engine_cc",
    "max_power_bhp", "seats", "fuel_tank_l", "is_premium_brand",
]
CATEGORICAL_CANDIDATES = [
    "brand", "car_model", "fuel_type", "transmission", "body_type", "seller_type",
    "location", "source", "drivetrain",
]
TARGET = "price_inr"
# columns that must never be used as model inputs
FORBIDDEN_FEATURES = {"price_inr", "price_segment", "log_price", "is_price_outlier", "listing_id"}


def add_features(df: pd.DataFrame, reference_year: int, premium_brands: List[str]) -> pd.DataFrame:
    out = df.copy()
    out["vehicle_age"] = (reference_year - pd.to_numeric(out["year"], errors="coerce")).clip(lower=0)
    km = pd.to_numeric(out.get("km_driven"), errors="coerce")
    out["km_driven"] = km
    out["km_per_year"] = km / out["vehicle_age"].clip(lower=1)
    brand = out["brand"].astype("object")
    model = out["model"].astype("object") if "model" in out else pd.Series(np.nan, index=out.index)
    out["car_model"] = [
        (f"{b} {m}" if isinstance(b, str) and isinstance(m, str) else (b if isinstance(b, str) else np.nan))
        for b, m in zip(brand, model)
    ]
    prem = {p.lower() for p in premium_brands}
    out["is_premium_brand"] = brand.map(lambda b: float(isinstance(b, str) and b.lower() in prem))
    return out


def add_analytics_columns(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Price-dependent descriptive columns used only for dashboards/EDA (never as model inputs)."""
    out = df.copy()
    seg = cfg["price_segments_inr"]
    out["price_segment"] = pd.cut(out["price_inr"], bins=seg["edges"], labels=seg["labels"], right=False).astype("object")
    out["age_bucket"] = pd.cut(out["vehicle_age"], bins=[-1, 2, 5, 8, 12, 100],
                               labels=["0-2 yrs", "3-5 yrs", "6-8 yrs", "9-12 yrs", "13+ yrs"]).astype("object")
    out["km_bucket"] = pd.cut(out["km_driven"], bins=[-1, 20000, 50000, 100000, 150000, 1e9],
                              labels=["<20k", "20-50k", "50-100k", "100-150k", "150k+"]).astype("object")
    return out


def select_feature_columns(df: pd.DataFrame, min_fraction: float = 0.5) -> Tuple[List[str], List[str]]:
    """Choose usable features dynamically from what the real dataset actually contains."""
    numeric, categorical = [], []
    for c in NUMERIC_CANDIDATES:
        if c in df.columns and df[c].notna().mean() >= min_fraction and df[c].nunique(dropna=True) > 1:
            numeric.append(c)
    for c in CATEGORICAL_CANDIDATES:
        if c in df.columns and df[c].notna().mean() >= min_fraction and df[c].nunique(dropna=True) > 1:
            categorical.append(c)
    assert not (set(numeric + categorical) & FORBIDDEN_FEATURES)
    return numeric, categorical


def prepare_model_frame(df: pd.DataFrame, numeric: List[str], categorical: List[str]) -> pd.DataFrame:
    """Return exactly the model input columns, in a fixed order and dtype.
    Missing columns become NaN so a prediction row with fewer inputs still works."""
    out = pd.DataFrame(index=df.index)
    for c in numeric:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float) if c in df else np.nan
    for c in categorical:
        out[c] = df[c].astype("object") if c in df else np.nan
        out[c] = out[c].where(out[c].notna(), np.nan)
    return out
