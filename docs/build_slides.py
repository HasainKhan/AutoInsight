#!/usr/bin/env python
"""Generate presentation slides (.pptx). Uses results/ if present, else placeholders.  Usage: python docs/build_slides.py"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
NAVY = RGBColor(0x0B, 0x25, 0x45)


def load(n):
    p = RES / n
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


import _findings
F = _findings.compute() or {}
metrics, prov, clean = load("metrics.json"), load("data_provenance.json"), load("cleaning_report.json")
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
blank = prs.slide_layouts[6]


def slide(title, bullets=None, image=None, notes=None):
    s = prs.slides.add_slide(blank)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.1)); bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    tf = bar.text_frame; tf.text = title; tf.paragraphs[0].font.size = Pt(30); tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
    width = Inches(6.3) if image and (FIG / image).exists() else Inches(12)
    if bullets:
        box = s.shapes.add_textbox(Inches(0.6), Inches(1.4), width, Inches(5.6)).text_frame; box.word_wrap = True
        for i, b in enumerate(bullets):
            p = box.paragraphs[0] if i == 0 else box.add_paragraph()
            p.text = "• " + b; p.font.size = Pt(20); p.space_after = Pt(10)
    if image and (FIG / image).exists():
        s.shapes.add_picture(str(FIG / image), Inches(7.0), Inches(1.5), width=Inches(5.9))
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


PH = "[Fill after running the pipeline]"
slide("AutoInsight AI", ["Intelligent Automobile Market Analytics and Used-Car Price Prediction",
                          "MCA Final-Year Project", "Lavanya J  |  SCA25MCA110", "Guide: Ms. Sumana  |  School of Computer Application"])
slide("Problem and Objectives", ["Used-car listing prices vary widely and are hard to judge", "Goal: explainable price prediction + market analytics",
                                  "Compare 4 ML models; explain with SHAP", "Power BI dashboard + Streamlit app"])
slide("Datasets", ([f"{n}: {e[0]['file']} - {e[0]['raw_shape'][0]:,} rows" for n, e in prov["datasets"].items()]
                   + ([f"Not integrated (no verified file): {', '.join(prov['unavailable'])}"] if prov["unavailable"] else [])) if prov
      else ["CarDekho used-car listings", "Cars24 (only if verified)", PH])
slide("Architecture", ["Raw CSV -> standardise -> clean -> features", "EDA | Train 4 models (CV) | Explain (SHAP)",
                        "Exports: model, Power BI CSVs", "Streamlit app + Power BI dashboard"])
slide("Data Preprocessing", ([f"{k.replace('_',' ')}: {v}" for k, v in clean.items() if isinstance(v, int)][:8]) if clean else [PH])
slide("Exploratory Analysis", ([F[k].split(". ")[0] for k in ["brands", "fuel", "source"] if k in F] + ["Counts = listings, not sales/demand"]) or [PH], "eda_depreciation_age.png")
slide("Machine Learning Models", ["Linear Regression (baseline)", "Decision Tree", "Random Forest", "XGBoost",
                                   "Log-price target; randomised search + K-fold CV; selected by CV RMSE"])
if metrics:
    rows = [f"{r['model']}: MAE {r['test_mae']:,.0f} | RMSE {r['test_rmse']:,.0f} | R2 {r['test_r2']:.3f}" for r in metrics["comparison"]]
    slide("Results (held-out test set)", rows + [f"Selected: {metrics['best_model']}"], "model_comparison.png")
else:
    slide("Results (held-out test set)", [PH], "model_comparison.png")
slide("Actual vs Predicted", [PH if not metrics else "Points near the diagonal = accurate predictions"], "actual_vs_predicted.png")
slide("Explainable AI (SHAP)", ["Global importance: which inputs drive predictions", "Per-prediction explanations in the app",
                                 "Explanations are NOT causal claims"], "shap_global_importance.png")
slide("Power BI Dashboard", ["Page 1 Market overview", "Page 2 Brand and model", "Page 3 Depreciation", "Page 4 ML performance",
                              "Page 5 Market intelligence", "[Insert screenshots after building the .pbix]"])
slide("Streamlit Application", ["Input validation -> same preprocessing -> prediction", "SHAP explanation + comparable listings",
                                 "Limitations shown to the user", "[Insert screenshots]"])
slide("Testing", ["Unit + integration tests (data, features, models, persistence, validation, exports)",
                   "Training/prediction consistency test", "No train/test overlap test; no target leakage test"])
slide("Limitations and Future Work", ["Listing prices, not sale prices", "No condition/accident/service data",
                                       "Add listing dates, intervals, deployment"])
slide("Conclusion", ["[Summarise real results]", "Thank you - Questions?"])
out = Path(__file__).resolve().parent / "AutoInsight_AI_Slides.pptx"
prs.save(out); print("Slides written:", out, "| results used:", bool(metrics))
