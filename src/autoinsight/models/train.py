"""Model training, hyper-parameter tuning, model selection and persistence."""
from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from ..config import get_path
from ..evaluation.metrics import regression_metrics
from ..features.engineering import (TARGET, add_features, prepare_model_frame, select_feature_columns)
from ..utils.io_utils import save_json
from ..utils.logging_utils import get_logger

log = get_logger()

try:  # optional dependency
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:  # pragma: no cover - depends on environment
    XGBRegressor = None
    HAS_XGB = False


def build_preprocessor(numeric, categorical, min_freq: int = 5) -> ColumnTransformer:
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                              ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq,
                                     sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def _wrap(preprocessor, estimator, log_target: bool):
    pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    return TransformedTargetRegressor(regressor=pipe, check_inverse=False)


def candidate_models(rs: int, overrides: Optional[Dict[str, Dict[str, list]]] = None) -> Dict[str, Tuple[Any, Dict[str, list]]]:
    """name -> (estimator, search space). Parameter names are for the inner pipeline's 'model' step."""
    models: Dict[str, Tuple[Any, Dict[str, list]]] = {
        "Linear Regression": (LinearRegression(), {}),
        "Decision Tree": (DecisionTreeRegressor(random_state=rs),
                          {"max_depth": [None, 6, 10, 15, 20], "min_samples_leaf": [1, 3, 5, 10],
                           "min_samples_split": [2, 10, 20]}),
        "Random Forest": (RandomForestRegressor(random_state=rs, n_jobs=-1),
                          {"n_estimators": [100, 200, 300], "max_depth": [None, 10, 20, 30],
                           "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.5, 1.0]}),
    }
    if HAS_XGB:
        models["XGBoost"] = (XGBRegressor(random_state=rs, n_jobs=-1, tree_method="hist", verbosity=0),
                             {"n_estimators": [200, 400, 600], "max_depth": [3, 5, 7],
                              "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
                              "colsample_bytree": [0.7, 0.85, 1.0]})
    for name, space in (overrides or {}).items():       # optional narrower grids (config: model.search_space_overrides)
        if name in models and space:
            models[name] = (models[name][0], space)
    return models


def build_catalog(df: pd.DataFrame) -> Dict[str, Any]:
    """Option lists for the Streamlit form, taken from the real training data."""
    cat: Dict[str, Any] = {}
    cat["brands"] = sorted(df["brand"].dropna().unique().tolist())
    cat["models_by_brand"] = {b: sorted(g["model"].dropna().unique().tolist()) for b, g in df.groupby("brand")}
    for col in ["fuel_type", "transmission", "seller_type", "location", "source"]:
        cat[col] = sorted(df[col].dropna().unique().tolist()) if col in df else []
    return cat


def _fingerprint(X_train: pd.DataFrame, mc: Dict[str, Any], numeric, categorical) -> str:
    import hashlib, json
    payload = json.dumps({"idx": [int(i) for i in X_train.index[:50]], "n": int(len(X_train)), "mc": mc,
                          "num": numeric, "cat": categorical}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def train_and_compare(df: pd.DataFrame, cfg: Dict[str, Any], save: bool = True,
                      only: Optional[list] = None, resume: bool = False) -> Dict[str, Any]:
    """``resume=True`` caches each finished model under models/_checkpoints and reuses it when the data,
    split, features and model settings are unchanged (useful when a long tuning run is interrupted)."""
    mc = cfg["model"]
    rs = mc["random_state"]
    models_dir = get_path(cfg, "models_dir", create=True)
    results_dir = get_path(cfg, "results_dir", create=True)

    data = add_features(df, cfg["reference_year"], cfg["premium_brands"])
    numeric, categorical = select_feature_columns(data, mc["min_feature_non_null_fraction"])
    X_all = prepare_model_frame(data, numeric, categorical)
    y_all = data[TARGET].astype(float)

    idx = np.arange(len(data))
    tr_idx, te_idx = train_test_split(idx, test_size=mc["test_size"], random_state=rs)
    X_train, X_test = X_all.iloc[tr_idx], X_all.iloc[te_idx]
    y_train, y_test = y_all.iloc[tr_idx], y_all.iloc[te_idx]
    log.info("Train rows: %d | Test rows: %d | numeric=%s | categorical=%s",
             len(X_train), len(X_test), numeric, categorical)

    kf = KFold(n_splits=mc["cv_folds"], shuffle=True, random_state=rs)
    scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

    fitted: Dict[str, Any] = {}
    rows, skipped = [], {}
    if not HAS_XGB:
        skipped["XGBoost"] = "xgboost is not installed in this environment (pip install xgboost)"
    fp = _fingerprint(X_train, mc, numeric, categorical)
    ckpt_dir = models_dir / "_checkpoints"
    if resume:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    for name, (est, space) in candidate_models(rs, mc.get("search_space_overrides")).items():
        if only and name not in only:
            continue
        ckpt = ckpt_dir / f"{name.lower().replace(' ', '_')}.joblib"
        if resume and ckpt.exists():
            cached = joblib.load(ckpt)
            if cached.get("fingerprint") == fp:
                log.info("Reusing checkpoint for %s", name)
                rows.append(cached["row"]); fitted[name] = cached["model"]
                continue
        log.info("Training %s ...", name)
        base = _wrap(build_preprocessor(numeric, categorical, mc["min_category_frequency"]), est, mc["log_target"])
        best_params: Dict[str, Any] = {}
        if space:
            n_combos = int(np.prod([len(v) for v in space.values()]))
            search = RandomizedSearchCV(
                base, {f"regressor__model__{k}": v for k, v in space.items()},
                n_iter=min(mc["search_iterations"], n_combos), cv=kf, scoring="neg_root_mean_squared_error",
                random_state=rs, n_jobs=mc["n_jobs"], refit=True,
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_
            best_params = {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()}
        else:
            best = base.fit(X_train, y_train)

        cv = cross_validate(clone(best), X_train, y_train, cv=kf, scoring=scoring, n_jobs=mc["n_jobs"])
        pred = best.predict(X_test)
        test = regression_metrics(y_test.values, pred)
        row = {
            "model": name,
            "cv_rmse_mean": float(-cv["test_rmse"].mean()), "cv_rmse_std": float(cv["test_rmse"].std()),
            "cv_mae_mean": float(-cv["test_mae"].mean()), "cv_r2_mean": float(cv["test_r2"].mean()),
            "test_mae": test["mae"], "test_rmse": test["rmse"], "test_r2": test["r2"],
            "test_mape_pct": test["mape_pct"], "test_median_ape_pct": test["median_ape_pct"],
            "best_params": best_params,
        }
        rows.append(row)
        fitted[name] = best
        if resume:
            joblib.dump({"fingerprint": fp, "row": row, "model": best}, ckpt)

    if not rows:
        raise RuntimeError("No models were trained.")
    comparison = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    best_name = comparison.loc[0, "model"]  # selected on CROSS-VALIDATION (training data only)
    log.info("Selected model (lowest CV RMSE): %s", best_name)

    best_pred = fitted[best_name].predict(X_test)
    pred_df = pd.DataFrame({
        "listing_id": data["listing_id"].iloc[te_idx].values if "listing_id" in data else te_idx,
        "brand": data["brand"].iloc[te_idx].values,
        "fuel_type": data["fuel_type"].iloc[te_idx].values,
        "vehicle_age": data["vehicle_age"].iloc[te_idx].values,
        "actual_price": y_test.values,
        "predicted_price": best_pred,
    })
    pred_df["residual"] = pred_df["actual_price"] - pred_df["predicted_price"]
    pred_df["abs_pct_error"] = (pred_df["residual"].abs() / pred_df["actual_price"]) * 100

    train_ranges = {c: [float(X_train[c].min()), float(X_train[c].max())] for c in numeric if X_train[c].notna().any()}
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "selection_rule": "lowest mean cross-validated RMSE on the training split; test split used only for final reporting",
        "numeric_features": numeric, "categorical_features": categorical,
        "reference_year": cfg["reference_year"], "premium_brands": cfg["premium_brands"],
        "log_target": mc["log_target"], "random_state": rs, "test_size": mc["test_size"],
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "train_ranges": train_ranges, "catalog": build_catalog(df),
        "skipped_models": skipped,
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    result = {"comparison": comparison, "predictions": pred_df, "metadata": metadata, "models": fitted,
              "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test, "best_name": best_name}

    if save:
        for name, model in fitted.items():
            joblib.dump(model, models_dir / f"{name.lower().replace(' ', '_')}.joblib")
        joblib.dump(fitted[best_name], models_dir / "best_model.joblib")
        save_json(metadata, models_dir / "metadata.json")
        comp_out = comparison.copy()
        comp_out["best_params"] = comp_out["best_params"].astype(str)
        comp_out.to_csv(results_dir / "model_comparison.csv", index=False)
        pred_df.to_csv(results_dir / "predictions_test.csv", index=False)
        save_json({"comparison": comparison.to_dict(orient="records"), "best_model": best_name,
                   "skipped_models": skipped}, results_dir / "metrics.json")
    return result
