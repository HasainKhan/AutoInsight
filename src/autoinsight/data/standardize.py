"""Schema discovery and standardisation.

Different public used-car files use different column names and units
(``Kilometer`` vs ``km_driven``, price in rupees vs lakh, ``"1197 cc"`` strings ...).
This module maps them onto ONE canonical schema while keeping the source name.
Nothing is imputed or invented here: unparseable values become NaN.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = [
    "source", "name_raw", "brand", "model", "year", "price_inr", "km_driven",
    "fuel_type", "transmission", "body_type", "owner", "seller_type", "location",
    "mileage_kmpl", "engine_cc", "max_power_bhp", "seats", "color",
    "drivetrain", "fuel_tank_l", "listing_date",
]

# canonical name -> acceptable (normalised) source column names, in priority order
ALIASES: Dict[str, list] = {
    "name_raw": ["name", "car_name", "title", "car"],
    "brand": ["make", "brand", "maker", "manufacturer"],
    "model": ["model", "car_model"],
    "year": ["year", "manufacturing_year", "year_of_manufacture", "registration_year", "model_year", "mfg_year"],
    "price": ["price", "selling_price", "sale_price", "listing_price", "asking_price", "price_inr"],
    "km_driven": ["kilometer", "kilometers", "km_driven", "kms_driven", "kilometers_driven", "kilometers_run", "odometer", "distance"],
    "fuel_type": ["fuel_type", "fuel"],
    "transmission": ["transmission", "transmission_type", "drive"],
    "body_type": ["body_type", "car_type", "type"],
    "owner": ["owner", "owner_type", "ownership", "previous_owners", "no_of_owners"],
    "seller_type": ["seller_type", "seller"],
    "location": ["location", "city", "registered_city"],
    "mileage_kmpl": ["mileage", "mileage_kmpl", "fuel_efficiency"],
    "engine_cc": ["engine", "engine_cc", "engine_capacity", "engine_displacement"],
    "max_power_bhp": ["max_power", "max_power_bhp", "power"],
    "seats": ["seating_capacity", "seats", "seat"],
    "color": ["color", "colour"],
    "drivetrain": ["drivetrain"],
    "fuel_tank_l": ["fuel_tank_capacity"],
    "listing_date": ["listing_date", "posted_date", "date_posted"],
}

MULTIWORD_BRANDS = [
    "land rover", "mercedes-benz", "mercedes benz", "maruti suzuki", "force motors",
    "rolls royce", "rolls-royce", "aston martin", "alfa romeo", "mg motor", "ashok leyland",
]
BRAND_FIXES = {
    "maruti suzuki": "Maruti", "maruti": "Maruti", "mercedes benz": "Mercedes-Benz",
    "mercedes-benz": "Mercedes-Benz", "mercedes": "Mercedes-Benz", "bmw": "Bmw",
    "vw": "Volkswagen", "mg motor": "Mg", "mg": "Mg", "rolls royce": "Rolls-Royce",
    "rolls-royce": "Rolls-Royce", "land rover": "Land Rover",
}


def normalise_column_name(col: Any) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(col).strip().lower()).strip("_")


def parse_number(series: pd.Series) -> pd.Series:
    """Extract the first number from values like '1,197 cc' or '82 bhp @ 6000 rpm'."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned = series.astype("string").str.replace(",", "", regex=False)
    extracted = cleaned.str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(extracted, errors="coerce").astype(float)


def standardise_fuel(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    s = str(value).strip().lower()
    for key, label in [("petrol", "Petrol"), ("diesel", "Diesel"), ("cng", "CNG"),
                       ("lpg", "LPG"), ("electric", "Electric"), ("hybrid", "Hybrid")]:
        if key in s:
            return label
    return "Other" if s else None


def standardise_transmission(value: Any) -> Optional[str]:
    if pd.isna(value):
        return None
    s = str(value).strip().lower()
    if "manual" in s:
        return "Manual"
    if "auto" in s or "amt" in s or "cvt" in s or "dct" in s:
        return "Automatic"
    return "Other" if s else None


def standardise_owner(value: Any) -> float:
    """Map ownership text/number onto 0 (test drive) .. 4 (fourth or above)."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(min(max(value, 0), 4))
    s = str(value).strip().lower()
    if "test" in s:
        return 0.0
    for key, num in [("first", 1), ("1st", 1), ("second", 2), ("2nd", 2),
                     ("third", 3), ("3rd", 3), ("fourth", 4), ("4th", 4), ("above", 4)]:
        if key in s:
            return float(num)
    m = re.search(r"\d+", s)
    return float(min(int(m.group()), 4)) if m else np.nan


RTO_STATES = {
    "AN": "Andaman & Nicobar", "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh", "AS": "Assam", "BR": "Bihar",
    "CG": "Chhattisgarh", "CH": "Chandigarh", "DD": "Daman & Diu", "DL": "Delhi", "DN": "Dadra & Nagar Haveli",
    "GA": "Goa", "GJ": "Gujarat", "HP": "Himachal Pradesh", "HR": "Haryana", "JH": "Jharkhand",
    "JK": "Jammu & Kashmir", "KA": "Karnataka", "KL": "Kerala", "LA": "Ladakh", "LD": "Lakshadweep",
    "MH": "Maharashtra", "ML": "Meghalaya", "MN": "Manipur", "MP": "Madhya Pradesh", "MZ": "Mizoram",
    "NL": "Nagaland", "OD": "Odisha", "OR": "Odisha", "PB": "Punjab", "PY": "Puducherry", "RJ": "Rajasthan",
    "SK": "Sikkim", "TN": "Tamil Nadu", "TR": "Tripura", "TS": "Telangana", "TG": "Telangana",
    "UK": "Uttarakhand", "UA": "Uttarakhand", "UP": "Uttar Pradesh", "WB": "West Bengal",
}
_RTO_RE = re.compile(r"^([A-Za-z]{2})[- ]?\d{1,3}[A-Za-z]{0,2}$")


def standardise_location(value: Any) -> Optional[str]:
    """RTO registration codes (e.g. 'HR-26') become the state; other text (e.g. a city) is title-cased.
    NOTE: granularity therefore differs by source (state for RTO codes, city for city names)."""
    if pd.isna(value) or not str(value).strip():
        return None
    s = str(value).strip()
    m = _RTO_RE.match(s)
    if m:
        return RTO_STATES.get(m.group(1).upper(), "Unknown RTO")
    return s.title()


_BODY = {"hatchback": "Hatchback", "sedan": "Sedan", "suv": "SUV", "lux_suv": "Luxury SUV",
         "lux_sedan": "Luxury Sedan", "luxury suv": "Luxury SUV", "luxury sedan": "Luxury Sedan"}


def standardise_body_type(value: Any) -> Optional[str]:
    if pd.isna(value) or not str(value).strip():
        return None
    s = str(value).strip().lower()
    return _BODY.get(s, str(value).strip().title())


_JOIN_FIRST = {"new", "grand", "elite", "wagon"}
_FAMILY_PAIRS = {("swift", "dzire"), ("innova", "crysta"), ("vitara", "brezza"), ("alto", "k10")}


def model_family(rest: Optional[str]) -> Optional[str]:
    """Reduce 'Swift Dzire VDI' / 'S PRESSO' / 'XUV 300 W8' to a comparable model-family name."""
    if rest is None or pd.isna(rest) or not str(rest).strip():
        return None
    toks = str(rest).split()
    first = toks[0]
    if len(toks) > 1:
        nxt = toks[1]
        if (len(first) == 1 or first.lower() in _JOIN_FIRST or (first.isalpha() and len(first) <= 3 and nxt[:1].isdigit())
                or (first.lower(), nxt.lower()) in _FAMILY_PAIRS):
            return f"{first} {nxt}"
    return first


def split_brand_model(name: Any) -> Tuple[Optional[str], Optional[str]]:
    """Derive (brand, model) from a free-text car name such as 'Maruti Swift Dzire VDI'."""
    if pd.isna(name):
        return None, None
    text = re.sub(r"^\s*\d{4}\s+", "", str(name).strip())  # drop a leading year
    if not text:
        return None, None
    low = text.lower()
    for mw in MULTIWORD_BRANDS:
        if low.startswith(mw + " ") or low == mw:
            rest = text[len(mw):].strip()
            return mw, model_family(rest)
    parts = text.split()
    return parts[0], (model_family(" ".join(parts[1:])) if len(parts) > 1 else None)


def _clean_brand(value: Any) -> Optional[str]:
    if pd.isna(value):
        return None
    s = str(value).strip()
    if not s:
        return None
    return BRAND_FIXES.get(s.lower(), s.title())


def _clean_model(value: Any) -> Optional[str]:
    if pd.isna(value):
        return None
    s = str(value).strip()
    return s.title() if s else None


def detect_price_unit(prices: pd.Series, declared: str = "auto") -> Tuple[float, str]:
    """Return (multiplier to rupees, unit label). 'auto' treats a median < 1000 as lakh."""
    declared = (declared or "auto").lower()
    if declared in ("inr", "rupee", "rupees"):
        return 1.0, "inr (declared)"
    if declared == "lakh":
        return 1e5, "lakh (declared)"
    valid = prices.dropna()
    valid = valid[valid > 0]
    if valid.empty:
        return 1.0, "inr (no valid prices)"
    if valid.median() < 1000:
        return 1e5, "lakh (auto-detected: median < 1000)"
    return 1.0, "inr (auto-detected)"


def standardise_schema(raw: pd.DataFrame, source: str, price_unit: str = "auto") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Map a raw listing table onto the canonical schema. Returns (frame, info)."""
    if raw is None or raw.empty:
        raise ValueError(f"Dataset '{source}' is empty.")
    df = raw.copy()
    original_columns = list(df.columns)
    df.columns = [normalise_column_name(c) for c in df.columns]
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    used: set = set()
    mapping: Dict[str, str] = {}
    out = pd.DataFrame(index=df.index)
    for canon, candidates in ALIASES.items():
        for cand in candidates:
            if cand in df.columns and cand not in used:
                out[canon] = df[cand]
                used.add(cand)
                mapping[canon] = cand
                break
        else:
            out[canon] = np.nan

    missing_required = [c for c in ("price", "year") if c not in mapping]
    if missing_required:
        raise ValueError(
            f"Dataset '{source}' lacks required column(s) {missing_required}. "
            f"Columns found: {original_columns}. Add aliases in data/standardize.py."
        )

    # numeric fields
    for col in ["year", "price", "km_driven", "mileage_kmpl", "engine_cc", "max_power_bhp", "seats", "fuel_tank_l"]:
        out[col] = parse_number(out[col])

    multiplier, unit_label = detect_price_unit(out["price"], price_unit)
    out["price_inr"] = out["price"] * multiplier
    out = out.drop(columns=["price"])

    # brand / model
    if out["brand"].isna().all() and not out["name_raw"].isna().all():
        bm = out["name_raw"].apply(split_brand_model)
        out["brand"] = bm.apply(lambda t: t[0])
        out["model"] = bm.apply(lambda t: t[1])
    elif out["model"].isna().all() and not out["name_raw"].isna().all():
        out["model"] = out["name_raw"].apply(lambda n: split_brand_model(n)[1])
    out["brand"] = out["brand"].apply(_clean_brand)
    out["model"] = out["model"].apply(lambda v: _clean_model(model_family(v)) if pd.notna(v) else None)

    out["fuel_type"] = out["fuel_type"].apply(standardise_fuel)
    out["transmission"] = out["transmission"].apply(standardise_transmission)
    out["owner"] = out["owner"].apply(standardise_owner)
    out["location"] = out["location"].apply(standardise_location)
    out["body_type"] = out["body_type"].apply(standardise_body_type)
    for col in ["seller_type", "color", "drivetrain"]:
        out[col] = out[col].apply(lambda v: str(v).strip().title() if pd.notna(v) and str(v).strip() else None)
    out["listing_date"] = pd.to_datetime(out["listing_date"], errors="coerce")

    out["source"] = source
    out = out[CANONICAL_COLUMNS].reset_index(drop=True)

    info = {
        "source": source,
        "rows": int(len(out)),
        "original_columns": [str(c) for c in original_columns],
        "column_mapping": mapping,
        "price_unit_applied": unit_label,
        "canonical_columns_all_missing": [c for c in CANONICAL_COLUMNS if out[c].isna().all()],
    }
    return out, info
