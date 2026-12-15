"""Explainability: permutation importance (always available) and SHAP (if installed).

IMPORTANT: explanations describe how the MODEL maps inputs to predicted listing price.
They are associations learned from listing data, NOT causal effects. SHAP values here are in
log-price units (the model is trained on log(1+price)); exp(value)-1 approximates the
multiplicative % effect on price.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from ..utils.logging_utils import get_logger

log = get_logger()
try:
    import shap
    HAS_SHAP = True
except Exception:  # pragma: no cover
    shap = None
    HAS_SHAP = False

TREE_NAMES = ("DecisionTree", "RandomForest", "XGB", "GradientBoosting")


def _parts(fitted):
    pipe = fitted.regressor_
    return pipe.named_steps["prep"], pipe.named_steps["model"]


def group_feature_names(encoded_names: List[str], original_features: List[str]) -> List[str]:
    """Map encoded columns ('num__vehicle_age', 'cat__brand_Maruti') back to original features."""
    grouped = []
    for name in encoded_names:
        base = name.split("__", 1)[1] if "__" in name else name
        match = next((f for f in sorted(original_features, key=len, reverse=True)
                      if base == f or base.startswith(f + "_")), base)
        grouped.append(match)
    return grouped


def permutation_feature_importance(fitted, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5,
                                   random_state: int = 42, max_rows: int = 2000) -> pd.DataFrame:
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=random_state)
        y = y.loc[X.index]
    res = permutation_importance(fitted, X, y, n_repeats=n_repeats, random_state=random_state,
                                 scoring="neg_mean_absolute_error", n_jobs=1)
    df = pd.DataFrame({"feature": X.columns, "importance": res.importances_mean,
                       "importance_std": res.importances_std})
    df["method"] = "permutation (increase in MAE, INR)"
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


class ShapExplainer:
    """Wraps a fitted TransformedTargetRegressor(Pipeline(prep, model))."""

    def __init__(self, fitted, background: pd.DataFrame, numeric: List[str], categorical: List[str]):
        if not HAS_SHAP:
            raise RuntimeError("shap is not installed (pip install shap).")
        self.fitted = fitted
        self.prep, self.model = _parts(fitted)
        self.original = numeric + categorical
        bg = self.prep.transform(background)
        self.encoded_names = list(self.prep.get_feature_names_out())
        self.groups = group_feature_names(self.encoded_names, self.original)
        name = type(self.model).__name__
        if any(t in name for t in TREE_NAMES):
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.LinearExplainer(self.model, bg)
        self.base_value = float(np.ravel(self.explainer.expected_value)[0])

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.explainer.shap_values(self.prep.transform(X)))

    def global_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        sv = self.shap_values(X)
        per_enc = pd.DataFrame(np.abs(sv), columns=self.groups)
        agg = per_enc.T.groupby(level=0).sum().T.mean(axis=0)  # sum |SHAP| over one-hot columns, then mean over rows
        out = agg.rename("importance").reset_index().rename(columns={"index": "feature"})
        out["method"] = "mean |SHAP| (log-price units)"
        return out.sort_values("importance", ascending=False).reset_index(drop=True)

    def explain_one(self, row: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
        sv = self.shap_values(row)[0]
        df = pd.DataFrame({"feature": self.groups, "shap": sv}).groupby("feature", as_index=False)["shap"].sum()
        df["approx_pct_effect"] = (np.exp(df["shap"]) - 1) * 100
        df["abs"] = df["shap"].abs()
        return df.sort_values("abs", ascending=False).drop(columns="abs").head(top_n).reset_index(drop=True)

    def save_summary_plots(self, X: pd.DataFrame, figures_dir: Path, max_rows: int = 500) -> List[str]:
        figures_dir = Path(figures_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        Xs = X.sample(min(max_rows, len(X)), random_state=0)
        enc = self.prep.transform(Xs)
        paths = []
        plt.figure()
        shap.summary_plot(self.shap_values(Xs), enc, feature_names=self.encoded_names, max_display=15, show=False)
        p = figures_dir / "shap_summary_beeswarm.png"
        plt.tight_layout(); plt.savefig(p, dpi=130); plt.close()
        paths.append(str(p))
        imp = self.global_importance(Xs).head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(imp["feature"], imp["importance"], color="#1f77b4")
        ax.set_title("Global feature importance (mean |SHAP|, grouped by original feature)")
        fig.tight_layout()
        p2 = figures_dir / "shap_global_importance.png"
        fig.savefig(p2, dpi=130); plt.close(fig)
        paths.append(str(p2))
        return paths


def plot_contributions(contrib: pd.DataFrame, title: str = "Feature contributions to this prediction") -> plt.Figure:
    c = contrib.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(c["feature"], c["shap"], color=["#2ca02c" if v > 0 else "#d62728" for v in c["shap"]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP value (log-price units; + raises predicted price)")
    ax.set_title(title)
    fig.tight_layout()
    return fig
