"""Load the persisted model and predict with EXACTLY the training-time preprocessing."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from ..config import get_path
from ..features.engineering import add_features, prepare_model_frame
from ..utils.io_utils import load_json
from .validation import validate_input


class ModelNotTrainedError(FileNotFoundError):
    pass


class PricePredictor:
    def __init__(self, cfg: Dict[str, Any], models_dir: Optional[Path] = None):
        self.cfg = cfg
        mdir = Path(models_dir) if models_dir else get_path(cfg, "models_dir")
        model_path, meta_path = mdir / "best_model.joblib", mdir / "metadata.json"
        if not model_path.exists() or not meta_path.exists():
            raise ModelNotTrainedError(
                "No trained model found. Run `python scripts/run_pipeline.py` first (see README).")
        self.model = joblib.load(model_path)
        self.metadata = load_json(meta_path)

    def build_frame(self, clean_input: Dict[str, Any]) -> pd.DataFrame:
        row = pd.DataFrame([clean_input])
        for col in ("brand", "model", "year", "km_driven"):
            if col not in row:
                row[col] = np.nan
        feats = add_features(row, self.metadata["reference_year"], self.metadata["premium_brands"])
        return prepare_model_frame(feats, self.metadata["numeric_features"], self.metadata["categorical_features"])

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict(frame)

    def predict(self, raw_input: Dict[str, Any]) -> Dict[str, Any]:
        clean, errors, warnings = validate_input(raw_input, self.cfg, self.metadata)
        if errors:
            return {"ok": False, "errors": errors, "warnings": warnings}
        frame = self.build_frame(clean)
        price = float(self.predict_frame(frame)[0])
        return {"ok": True, "predicted_price_inr": price, "errors": [], "warnings": warnings,
                "model_name": self.metadata["best_model"], "frame": frame, "clean_input": clean}


def find_comparables(df: pd.DataFrame, clean_input: Dict[str, Any], reference_year: int, k: int = 5) -> pd.DataFrame:
    """Nearest listings in the cleaned data: same brand (and model if present), closest age and km."""
    pool = df[df["brand"] == clean_input.get("brand")]
    if clean_input.get("model"):
        same_model = pool[pool["model"] == clean_input["model"]]
        if len(same_model) >= k:
            pool = same_model
    if pool.empty:
        return pool
    age = reference_year - clean_input["year"]
    pool = pool.assign(_age=reference_year - pool["year"])
    d_age = (pool["_age"] - age) / max(pool["_age"].std(ddof=0), 1.0)
    km_sd = max(pool["km_driven"].std(ddof=0), 1.0) if pool["km_driven"].notna().any() else 1.0
    d_km = ((pool["km_driven"].fillna(pool["km_driven"].median()) - clean_input["km_driven"]) / km_sd)
    pool = pool.assign(_dist=np.sqrt(d_age ** 2 + d_km ** 2)).sort_values("_dist")
    cols = [c for c in ["listing_id", "source", "brand", "model", "year", "km_driven", "fuel_type",
                        "transmission", "owner", "location", "price_inr"] if c in pool.columns]
    return pool.head(k)[cols]
