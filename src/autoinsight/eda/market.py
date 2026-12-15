"""Market-intelligence tables. NOTE: counts are LISTING frequencies in the datasets,
not actual sales volumes or consumer demand."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def market_overview(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "total_listings": int(len(df)),
        "avg_price_inr": float(df["price_inr"].mean()),
        "median_price_inr": float(df["price_inr"].median()),
        "n_brands": int(df["brand"].nunique()),
        "n_models": int(df[["brand", "model"]].dropna().drop_duplicates().shape[0]),
        "year_range": [int(df["year"].min()), int(df["year"].max())],
        "sources": df["source"].value_counts().to_dict(),
    }


def brand_summary(df: pd.DataFrame, min_listings: int = 1) -> pd.DataFrame:
    g = df.groupby("brand").agg(listings=("price_inr", "size"), avg_price=("price_inr", "mean"),
                                median_price=("price_inr", "median"), avg_km=("km_driven", "mean"),
                                avg_year=("year", "mean")).reset_index()
    g["listing_share_pct"] = g["listings"] / g["listings"].sum() * 100
    return g[g["listings"] >= min_listings].sort_values("listings", ascending=False).reset_index(drop=True)


def model_popularity(df: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    g = df.dropna(subset=["model"]).groupby(["brand", "model"]).agg(
        listings=("price_inr", "size"), median_price=("price_inr", "median")).reset_index()
    return g.sort_values("listings", ascending=False).head(top).reset_index(drop=True)


def share_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    vc = df[col].value_counts(dropna=False).rename_axis(col).reset_index(name="listings")
    vc["share_pct"] = vc["listings"] / vc["listings"].sum() * 100
    return vc


def segment_table(df: pd.DataFrame) -> pd.DataFrame:
    return share_table(df.dropna(subset=["price_segment"]), "price_segment")


def depreciation_by_age(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("vehicle_age").agg(listings=("price_inr", "size"), median_price=("price_inr", "median"),
                                      avg_price=("price_inr", "mean")).reset_index()
    return g[g["listings"] >= 3]


def brand_retention(df: pd.DataFrame, min_listings: int = 30) -> pd.DataFrame:
    """Median price of 9-11 yr old cars as % of median price of 3-5 yr old cars, per brand (descriptive)."""
    rows = []
    for b, g in df.groupby("brand"):
        if len(g) < min_listings:
            continue
        young = g[(g["vehicle_age"] >= 3) & (g["vehicle_age"] <= 5)]["price_inr"]
        old = g[(g["vehicle_age"] >= 9) & (g["vehicle_age"] <= 11)]["price_inr"]
        if len(young) >= 5 and len(old) >= 5:
            rows.append({"brand": b, "median_price_3_5yr": young.median(), "median_price_9_11yr": old.median(),
                         "retention_pct": old.median() / young.median() * 100})
    cols = ["brand", "median_price_3_5yr", "median_price_9_11yr", "retention_pct"]
    return pd.DataFrame(rows, columns=cols).sort_values("retention_pct", ascending=False).reset_index(drop=True)


def annual_depreciation_by_group(df: pd.DataFrame, group_col: str, min_listings: int = 30) -> pd.DataFrame:
    """Descriptive: slope of log(price) on age within each group -> approx % value lost per year."""
    rows = []
    for key, g in df.dropna(subset=[group_col]).groupby(group_col):
        g = g[g["vehicle_age"].notna()]
        if len(g) < min_listings or g["vehicle_age"].nunique() < 3:
            continue
        slope = np.polyfit(g["vehicle_age"], np.log(g["price_inr"]), 1)[0]
        rows.append({group_col: key, "listings": len(g), "annual_depreciation_pct": (1 - np.exp(slope)) * 100})
    cols = [group_col, "listings", "annual_depreciation_pct"]
    return pd.DataFrame(rows, columns=cols).sort_values("annual_depreciation_pct").reset_index(drop=True)


def model_resale(df: pd.DataFrame, min_listings: int = 30) -> pd.DataFrame:
    d = df.dropna(subset=["model"]).copy()
    d["brand_model"] = d["brand"] + " " + d["model"]
    return annual_depreciation_by_group(d, "brand_model", min_listings)


def location_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df["location"].notna().sum() == 0:
        return pd.DataFrame(columns=["location", "listings", "median_price"])
    return (df.dropna(subset=["location"]).groupby("location")
            .agg(listings=("price_inr", "size"), median_price=("price_inr", "median"))
            .reset_index().sort_values("listings", ascending=False))


def source_comparison(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("source").agg(listings=("price_inr", "size"), avg_price=("price_inr", "mean"),
                                    median_price=("price_inr", "median"), avg_age=("vehicle_age", "mean"),
                                    avg_km=("km_driven", "mean")).reset_index()


def year_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Trend by manufacturing year (always available) and by listing month (only if a listing date exists)."""
    return df.groupby("year").agg(listings=("price_inr", "size"), median_price=("price_inr", "median")).reset_index()


def listing_date_trend(df: pd.DataFrame) -> pd.DataFrame:
    if "listing_date" not in df or df["listing_date"].notna().sum() == 0:
        return pd.DataFrame(columns=["month", "listings", "median_price"])
    d = df.dropna(subset=["listing_date"]).copy()
    d["month"] = d["listing_date"].dt.to_period("M").dt.to_timestamp()
    return d.groupby("month").agg(listings=("price_inr", "size"), median_price=("price_inr", "median")).reset_index()
