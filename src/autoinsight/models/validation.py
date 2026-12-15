"""Input validation for the prediction interface."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


def _num(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{value}' is not a number")
    if math.isnan(v) or math.isinf(v):
        raise ValueError("value must be finite")
    return v


def validate_input(raw: Dict[str, Any], cfg: Dict[str, Any],
                   metadata: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Return (clean_input, errors, warnings). Errors block prediction; warnings do not."""
    rng = cfg["input_ranges"]
    ref_year = cfg["reference_year"]
    errors: List[str] = []
    warnings: List[str] = []
    clean: Dict[str, Any] = {}

    brand = (raw.get("brand") or "").strip() if isinstance(raw.get("brand"), str) else ""
    if not brand:
        errors.append("Brand is required.")
    clean["brand"] = brand or None
    model = raw.get("model")
    clean["model"] = model.strip() if isinstance(model, str) and model.strip() else None

    required_numeric = {"year": True, "km_driven": True, "owner": True, "engine_cc": False,
                        "max_power_bhp": False, "mileage_kmpl": False, "seats": False}
    for key, required in required_numeric.items():
        try:
            v = _num(raw.get(key))
        except ValueError as exc:
            errors.append(f"{key}: {exc}")
            continue
        if v is None:
            if required:
                errors.append(f"{key} is required.")
            clean[key] = None
            continue
        lo, hi = rng[key]
        if key == "year":
            hi = min(hi, ref_year)
        if not (lo <= v <= hi):
            errors.append(f"{key} must be between {lo} and {hi} (got {v:g}).")
        clean[key] = v

    for key in ("fuel_type", "transmission", "seller_type", "location"):
        val = raw.get(key)
        clean[key] = val.strip() if isinstance(val, str) and val.strip() else None
    for key in ("fuel_type", "transmission"):
        if clean[key] is None:
            errors.append(f"{key} is required.")

    if not errors and metadata:
        cat = metadata.get("catalog", {})
        if cat.get("brands") and clean["brand"] not in cat["brands"]:
            warnings.append(f"Brand '{clean['brand']}' was not in the training data; the estimate is unreliable.")
        elif clean["model"] and clean["model"] not in cat.get("models_by_brand", {}).get(clean["brand"], []):
            warnings.append(f"Model '{clean['model']}' was not seen for {clean['brand']} in training; "
                            "the model falls back on brand-level patterns.")
        age = ref_year - clean["year"]
        for feat, val in (("vehicle_age", age), ("km_driven", clean["km_driven"]),
                          ("engine_cc", clean.get("engine_cc")), ("max_power_bhp", clean.get("max_power_bhp"))):
            r = metadata.get("train_ranges", {}).get(feat)
            if r and val is not None and not (r[0] <= val <= r[1]):
                warnings.append(f"{feat}={val:g} is outside the training range [{r[0]:g}, {r[1]:g}] (extrapolation).")
    return clean, errors, warnings
