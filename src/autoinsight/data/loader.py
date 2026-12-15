"""Dataset management: discover, read and combine the configured datasets."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..config import get_path
from ..utils.io_utils import sha256_of_file
from ..utils.logging_utils import get_logger
from .standardize import standardise_schema

log = get_logger()
SUPPORTED = {".csv", ".xlsx", ".xls"}


class DatasetNotFoundError(FileNotFoundError):
    """Raised when no raw dataset file can be found."""


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode {path} with utf-8 or latin-1.")
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def find_dataset_files(cfg: Dict[str, Any], name: str) -> List[Path]:
    ds = cfg["datasets"][name]
    folder = get_path(cfg, "raw_dir") / ds["dir"]
    if ds.get("file"):
        f = folder / ds["file"]
        return [f] if f.exists() else []
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)


def load_datasets(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load every enabled dataset that has a file; return (combined canonical frame, provenance).

    A dataset with no file is reported as 'not available' - it is never fabricated
    or silently replaced by another source.
    """
    frames: List[pd.DataFrame] = []
    provenance: Dict[str, Any] = {"datasets": {}, "unavailable": []}
    for name, ds in cfg["datasets"].items():
        if not ds.get("enabled", True):
            continue
        files = find_dataset_files(cfg, name)
        if not files:
            provenance["unavailable"].append(name)
            log.warning("No file found for dataset '%s' (folder data/raw/%s).", name, ds["dir"])
            continue
        if len(files) > 1:
            log.warning("Dataset '%s' has %d files; they are concatenated. Use config 'file' to pick one "
                        "if they are different versions of the same data.", name, len(files))
        entries = []
        for f in files:
            raw = read_table(f)
            std, info = standardise_schema(raw, source=name, price_unit=ds.get("price_unit", "auto"))
            info.update({"file": f.name, "sha256": sha256_of_file(f), "raw_shape": list(raw.shape)})
            std["source_file"] = f.name
            frames.append(std)
            entries.append(info)
        provenance["datasets"][name] = entries

    if not frames:
        raise DatasetNotFoundError(
            "No dataset files found. Place a CarDekho csv in data/raw/cardekho/ "
            "(and a verified Cars24 file in data/raw/cars24/, optional). See docs/DATASET_SOURCES.md."
        )
    combined = pd.concat(frames, ignore_index=True)
    provenance["sources_integrated"] = sorted(combined["source"].unique().tolist())
    provenance["both_sources_integrated"] = len(provenance["sources_integrated"]) >= 2
    return combined, provenance
