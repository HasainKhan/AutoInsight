"""Configuration loading. No hard-coded absolute paths anywhere in the project."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"


class ConfigError(Exception):
    """Raised when the configuration file is missing or malformed."""


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(
    path: Optional[Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load config.json, apply overrides, and resolve every path against ``base_dir``.

    ``base_dir`` defaults to the project root; tests pass a temp directory so
    that no test ever touches real project data.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {cfg_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Config file is not valid JSON: {cfg_path}: {exc}") from exc

    cfg = copy.deepcopy(cfg)
    if overrides:
        _deep_update(cfg, overrides)

    root = Path(base_dir) if base_dir else PROJECT_ROOT
    cfg["_root"] = str(root)
    cfg["abs_paths"] = {k: str((root / v).resolve()) for k, v in cfg["paths"].items()}
    return cfg


def get_path(cfg: Dict[str, Any], key: str, create: bool = False) -> Path:
    p = Path(cfg["abs_paths"][key])
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p
