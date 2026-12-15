#!/usr/bin/env python
"""Print the REAL schema of every raw dataset file and how it maps to the canonical schema.
Run this first after adding your CSV:  python scripts/inspect_dataset.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autoinsight.config import load_config  # noqa: E402
from autoinsight.data.loader import find_dataset_files, read_table  # noqa: E402
from autoinsight.data.standardize import standardise_schema  # noqa: E402

cfg = load_config()
for name in cfg["datasets"]:
    files = find_dataset_files(cfg, name)
    if not files:
        print(f"[{name}] no file found in data/raw/{cfg['datasets'][name]['dir']}/")
        continue
    for f in files:
        raw = read_table(f)
        print(f"\n[{name}] {f.name}  shape={raw.shape}")
        print("columns:", list(raw.columns))
        print("missing values per column:\n", raw.isna().sum()[raw.isna().sum() > 0].to_string() or "none")
        print("exact duplicate rows:", int(raw.duplicated().sum()))
        std, info = standardise_schema(raw, name, cfg["datasets"][name].get("price_unit", "auto"))
        print("column mapping:", info["column_mapping"])
        print("price unit applied:", info["price_unit_applied"])
        print("canonical columns with no data:", info["canonical_columns_all_missing"])
        print(std[["brand", "model", "year", "price_inr", "km_driven", "fuel_type", "transmission"]].head(5).to_string())
