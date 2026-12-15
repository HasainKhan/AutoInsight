"""Data cleaning. Rule-based (no statistics learned from the whole dataset), so it
cannot leak test information. Outliers are FLAGGED, not removed."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from .standardize import CANONICAL_COLUMNS


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    rep = pd.DataFrame({"missing": df.isna().sum(), "missing_pct": (df.isna().mean() * 100).round(2)})
    return rep.sort_values("missing", ascending=False)


def iqr_flags(series: pd.Series, k: float = 1.5) -> pd.Series:
    s = series.dropna()
    if s.empty:
        return pd.Series(False, index=series.index)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return (series < lo) | (series > hi)


def clean_listings(df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rules = cfg["validity_rules"]
    ref_year = cfg["reference_year"]
    report: Dict[str, Any] = {"rows_in": int(len(df))}
    out = df.copy()

    report["missing_before"] = missing_report(out[CANONICAL_COLUMNS]).to_dict()["missing"]

    # 1. essential fields
    essential = out["price_inr"].notna() & out["year"].notna() & out["brand"].notna()
    report["dropped_missing_essential"] = int((~essential).sum())
    out = out[essential]

    # 2. domain validity rules
    checks = {
        "invalid_year": (out["year"] < rules["min_year"]) | (out["year"] > ref_year),
        "invalid_price": (out["price_inr"] < rules["min_price_inr"]) | (out["price_inr"] > rules["max_price_inr"]),
        "invalid_km": out["km_driven"].notna() & ((out["km_driven"] < rules["min_km"]) | (out["km_driven"] > rules["max_km"])),
    }
    bad = pd.Series(False, index=out.index)
    for name, mask in checks.items():
        report[f"dropped_{name}"] = int(mask.sum())
        bad |= mask
    out = out[~bad]

    # 3. exact duplicates (same values in every canonical column)
    dup_mask = out.duplicated(subset=CANONICAL_COLUMNS, keep="first")
    report["duplicates_removed"] = int(dup_mask.sum())
    out = out[~dup_mask].reset_index(drop=True)

    # 4. flag outliers (kept in data; analysts decide)
    out["is_price_outlier"] = iqr_flags(np.log(out["price_inr"]))
    out["is_km_outlier"] = iqr_flags(out["km_driven"])
    report["price_outliers_flagged"] = int(out["is_price_outlier"].sum())
    report["km_outliers_flagged"] = int(out["is_km_outlier"].sum())

    out.insert(0, "listing_id", np.arange(1, len(out) + 1))
    report["rows_out"] = int(len(out))
    report["missing_after"] = missing_report(out[CANONICAL_COLUMNS]).to_dict()["missing"]
    report["note"] = ("Remaining missing values are NOT filled here; they are imputed inside the "
                      "model pipeline using statistics from the training split only.")
    return out, report
