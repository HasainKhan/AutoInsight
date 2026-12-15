from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path: Path) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


def plot_model_comparison(comparison: pd.DataFrame, figures_dir: Path) -> list:
    out = []
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title in zip(axes, ["test_mae", "test_rmse", "test_r2"], ["MAE (INR)", "RMSE (INR)", "R-squared"]):
        ax.bar(comparison["model"], comparison[col], color="#1f77b4")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    out.append(_save(fig, Path(figures_dir) / "model_comparison.png"))
    return out


def plot_actual_vs_predicted(pred: pd.DataFrame, figures_dir: Path) -> list:
    out = []
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pred["actual_price"], pred["predicted_price"], s=8, alpha=0.4)
    lim = [0, max(pred["actual_price"].max(), pred["predicted_price"].max())]
    ax.plot(lim, lim, "r--", label="perfect prediction")
    ax.set_xlabel("Actual listing price (INR)")
    ax.set_ylabel("Predicted listing price (INR)")
    ax.set_title("Actual vs predicted (test set)")
    ax.legend()
    out.append(_save(fig, Path(figures_dir) / "actual_vs_predicted.png"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(pred["residual"], bins=50, color="#2ca02c")
    ax.set_title("Residual distribution (actual - predicted)")
    ax.set_xlabel("Residual (INR)")
    out.append(_save(fig, Path(figures_dir) / "residuals.png"))
    return out
