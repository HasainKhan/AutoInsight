#!/usr/bin/env python
"""Run the whole AutoInsight AI pipeline:  python scripts/run_pipeline.py"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autoinsight.config import load_config  # noqa: E402
from autoinsight.data.loader import DatasetNotFoundError  # noqa: E402
from autoinsight.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="path to config.json (default: config/config.json)")
    ap.add_argument("--skip-eda", action="store_true")
    ap.add_argument("--skip-explain", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse finished per-model checkpoints (models/_checkpoints)")
    ap.add_argument("--quick", action="store_true", help="fewer search iterations / CV folds for a fast smoke run")
    args = ap.parse_args()
    overrides = {"model": {"search_iterations": 3, "cv_folds": 3}} if args.quick else None
    cfg = load_config(args.config, overrides)
    try:
        summary = run_pipeline(cfg, skip_eda=args.skip_eda, skip_explain=args.skip_explain, resume=args.resume)
    except DatasetNotFoundError as exc:
        print(f"\nERROR: {exc}\n")
        return 2
    print(f"\nBest model: {summary['best_model']}")
    for row in summary["comparison"]:
        print(f"  {row['model']:<18} test MAE={row['test_mae']:,.0f}  RMSE={row['test_rmse']:,.0f}  R2={row['test_r2']:.3f}")
    if "limitation" in summary:
        print("\nNOTE:", summary["limitation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
