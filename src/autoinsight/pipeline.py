"""End-to-end orchestration: load -> clean -> features -> EDA -> train -> evaluate -> explain -> Power BI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .config import get_path
from .data.loader import load_datasets
from .data.preprocessing import clean_listings
from .eda.analysis import run_eda
from .evaluation.plots import plot_actual_vs_predicted, plot_model_comparison
from .explain import shap_explain as sx
from .features.engineering import add_analytics_columns, add_features
from .models.train import train_and_compare
from .powerbi.export import export_powerbi
from .utils.io_utils import save_json
from .utils.logging_utils import get_logger

log = get_logger()


def run_pipeline(cfg: Dict[str, Any], skip_eda: bool = False, skip_explain: bool = False, resume: bool = False) -> Dict[str, Any]:
    processed = get_path(cfg, "processed_dir", create=True)
    results = get_path(cfg, "results_dir", create=True)
    figures = get_path(cfg, "figures_dir", create=True)
    summary: Dict[str, Any] = {}

    raw, provenance = load_datasets(cfg)
    summary["provenance"] = provenance
    if not provenance["both_sources_integrated"]:
        summary["limitation"] = (f"Only {provenance['sources_integrated']} integrated; unavailable: "
                                 f"{provenance['unavailable']}. Do not claim both sources were used.")
        log.warning(summary["limitation"])
    save_json(provenance, results / "data_provenance.json")

    clean, report = clean_listings(raw.drop(columns=["source_file"], errors="ignore"), cfg)
    summary["cleaning"] = report
    save_json(report, results / "cleaning_report.json")
    if len(clean) < 50:
        raise ValueError(f"Only {len(clean)} usable rows after cleaning - too few to train reliably.")

    full = add_analytics_columns(add_features(clean, cfg["reference_year"], cfg["premium_brands"]), cfg)
    clean.to_csv(processed / "listings_clean.csv", index=False)
    full.to_csv(processed / "listings_features.csv", index=False)

    if not skip_eda:
        eda = run_eda(full, figures)
        save_json(eda, results / "eda_summary.json")
        summary["eda_figures"] = eda["figures"]

    res = train_and_compare(clean, cfg, save=True, resume=resume)
    summary["best_model"] = res["best_name"]
    summary["comparison"] = res["comparison"].drop(columns=["best_params"]).to_dict(orient="records")
    plot_model_comparison(res["comparison"], figures)
    plot_actual_vs_predicted(res["predictions"], figures)

    meta = res["metadata"]
    best = res["models"][res["best_name"]]
    importance = sx.permutation_feature_importance(best, res["X_test"], res["y_test"],
                                                   random_state=cfg["model"]["random_state"])
    summary["explainability"] = {"permutation_importance": True, "shap": False}
    if not skip_explain and sx.HAS_SHAP:
        try:
            ex = sx.ShapExplainer(best, res["X_train"].sample(min(cfg["explain"]["background_rows"], len(res["X_train"])),
                                                              random_state=0),
                                  meta["numeric_features"], meta["categorical_features"])
            sample = res["X_test"].sample(min(cfg["explain"]["shap_sample_rows"], len(res["X_test"])), random_state=0)
            importance = pd.concat([ex.global_importance(sample), importance], ignore_index=True)
            ex.save_summary_plots(res["X_test"], figures, cfg["explain"]["shap_sample_rows"])
            summary["explainability"]["shap"] = True
        except Exception as exc:  # explainability must not break training
            log.warning("SHAP failed: %s", exc)
            summary["explainability"]["shap_error"] = str(exc)
    elif not sx.HAS_SHAP:
        summary["explainability"]["shap_note"] = "shap not installed; only permutation importance produced"
    importance.to_csv(results / "feature_importance.csv", index=False)

    pb = export_powerbi(full, get_path(cfg, "powerbi_dir", create=True), res["comparison"],
                        res["predictions"], importance, cfg["premium_brands"])
    summary["powerbi"] = pb
    save_json(summary, results / "pipeline_summary.json")
    log.info("Pipeline complete. Best model: %s", res["best_name"])
    return summary
