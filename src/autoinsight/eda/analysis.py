"""Exploratory data analysis: figures saved to results/figures + a JSON summary."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import market as mk

sns.set_theme(style="whitegrid")


def _save(fig, figures_dir: Path, name: str) -> str:
    figures_dir.mkdir(parents=True, exist_ok=True)
    p = figures_dir / name
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return str(p)


def run_eda(df: pd.DataFrame, figures_dir: Path) -> Dict[str, Any]:
    figures_dir = Path(figures_dir)
    figs: List[str] = []
    lakh = df["price_inr"] / 1e5

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(lakh, bins=60, ax=ax[0]); ax[0].set_title("Listing price distribution"); ax[0].set_xlabel("Price (lakh INR)")
    sns.histplot(np.log10(df["price_inr"]), bins=60, ax=ax[1], color="green"); ax[1].set_title("log10(price)")
    figs.append(_save(fig, figures_dir, "eda_price_distribution.png"))

    if df["km_driven"].notna().any():
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df["km_driven"].dropna().clip(upper=df["km_driven"].quantile(0.99)), bins=60, ax=ax)
        ax.set_title("Kilometres driven (clipped at 99th percentile for display)")
        figs.append(_save(fig, figures_dir, "eda_km_distribution.png"))

    top = mk.brand_summary(df).head(15)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=top, y="brand", x="listings", ax=ax[0], color="#1f77b4"); ax[0].set_title("Top brands by LISTING count")
    sns.barplot(data=top.sort_values("median_price", ascending=False), y="brand", x="median_price", ax=ax[1], color="#ff7f0e")
    ax[1].set_title("Median listing price (INR) of the same brands")
    figs.append(_save(fig, figures_dir, "eda_brand_listings_and_prices.png"))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, col in zip(ax, ["fuel_type", "transmission"]):
        t = mk.share_table(df, col)
        sns.barplot(data=t, x=col, y="listings", ax=a, color="#2ca02c"); a.set_title(f"Listings by {col}")
    figs.append(_save(fig, figures_dir, "eda_fuel_transmission.png"))

    dep = mk.depreciation_by_age(df)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(dep["vehicle_age"], dep["median_price"] / 1e5, marker="o")
    ax.set_xlabel("Vehicle age (years)"); ax.set_ylabel("Median listing price (lakh INR)")
    ax.set_title("Vehicle age vs median listing price")
    figs.append(_save(fig, figures_dir, "eda_depreciation_age.png"))

    sample = df.sample(min(5000, len(df)), random_state=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sample["km_driven"], sample["price_inr"] / 1e5, s=6, alpha=0.3)
    ax.set_xlabel("Kilometres driven"); ax.set_ylabel("Price (lakh INR)"); ax.set_title("Kilometres vs price (sample)")
    ax.set_xlim(0, sample["km_driven"].quantile(0.99) if sample["km_driven"].notna().any() else None)
    figs.append(_save(fig, figures_dir, "eda_km_vs_price.png"))

    fig, ax = plt.subplots(figsize=(9, 5))
    d20 = df[df["vehicle_age"] <= 20].assign(log_price=lambda x: np.log10(x["price_inr"]))
    sns.boxplot(data=d20, x="vehicle_age", y="log_price", ax=ax, color="#9ecae1")
    ax.set_ylabel("log10(price)"); ax.set_title("Price spread by vehicle age (outlier analysis)")
    figs.append(_save(fig, figures_dir, "eda_price_boxplot_by_age.png"))

    num = [c for c in ["price_inr", "vehicle_age", "km_driven", "km_per_year", "mileage_kmpl", "engine_cc",
                       "max_power_bhp", "seats", "owner"] if c in df and df[c].notna().sum() > 10]
    corr = df[num].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax); ax.set_title("Correlation matrix (Pearson)")
    figs.append(_save(fig, figures_dir, "eda_correlation.png"))

    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(miss.index[::-1], miss.values[::-1] * 100); ax.set_xlabel("% missing"); ax.set_title("Missing values by column")
        figs.append(_save(fig, figures_dir, "eda_missing_values.png"))

    if df["source"].nunique() > 1:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=df.assign(log_price=np.log10(df["price_inr"])), x="source", y="log_price", ax=ax)
        ax.set_title("Price by dataset source (log10)")
        figs.append(_save(fig, figures_dir, "eda_source_comparison.png"))

    summary = {
        "overview": mk.market_overview(df),
        "price_describe": df["price_inr"].describe().to_dict(),
        "correlation_with_price": corr["price_inr"].drop("price_inr").round(3).to_dict() if "price_inr" in corr else {},
        "figures": figs,
    }
    return summary
