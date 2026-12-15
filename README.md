# AutoInsight AI
**An Intelligent Automobile Market Analytics and Used-Car Price Prediction System Using Machine Learning and Business Intelligence** – MCA final-year project.

## What is in this package (and what is not)
| Component | Status |
|---|---|
| Data loading / schema standardisation / cleaning | Implemented, unit-tested |
| Feature engineering, EDA, market analytics | Implemented, tested |
| Linear Regression, Decision Tree, Random Forest | Implemented, tested |
| XGBoost | Implemented; runs automatically when `xgboost` is installed (**not executed during packaging – library unavailable there**) |
| SHAP explanations | Implemented; used when `shap` is installed, with permutation-importance fallback (**SHAP path not executed during packaging**) |
| Streamlit app (5 pages) | Written and syntax-checked; **not run during packaging** – test locally |
| Power BI CSV exports, DAX, build instructions | Implemented/tested exports; **`.pbix` NOT included** – built manually in Power BI Desktop |
| Report (.docx), slides (.pptx), viva Q&A | Generated with **placeholders** for results – no result numbers exist until you run the pipeline on real data |
| **Datasets** | Raw files **not bundled** (copy them in: `data/raw/cardekho/Car details v3.csv`, `data/raw/cars24/cars_24_combined.csv`) |
| Results | Real results from the two supplied datasets are included in `results/`, `data/processed/`, `data/powerbi/` |

**Important about the included results:** they were generated on the real data but in an environment **without XGBoost and SHAP**,
using `config/config_lite.json` (10 search iterations, 5-fold CV, reduced grids). So they cover Linear Regression, Decision Tree and
Random Forest only, with permutation importance instead of SHAP. Re-run locally with the default config
(`python scripts/run_pipeline.py`) to get XGBoost + SHAP; numbers will change slightly - rebuild the report/slides afterwards.
The tests use a tiny synthetic fixture (`tests/fixtures.py`) that exists only to exercise the code; it is never used for results.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start
1. Download the datasets (see `docs/DATASET_SOURCES.md`), put the CarDekho file in `data/raw/cardekho/`
   (and a verified Cars24 file, if you have one, in `data/raw/cars24/`). One file per folder.
2. Inspect the real schema and the column mapping:
   `python scripts/inspect_dataset.py`
   If a column is not recognised, add its name to `ALIASES` in `src/autoinsight/data/standardize.py`.
   If prices come out wrong (lakh vs rupees) set `price_unit` to `"inr"` or `"lakh"` in `config/config.json`.
3. Run everything: `python scripts/run_pipeline.py`  (`--quick` for a fast trial; `--config config/config_lite.json` for a faster, smaller search; `--resume` reuses finished models)
4. Run the tests: `python -m pytest tests` (or `python -m unittest discover -s tests -t .` with `PYTHONPATH=src:.`)
5. Launch the app: `streamlit run app/streamlit_app.py`
6. Build the Power BI report: follow `powerbi/POWERBI_INSTRUCTIONS.md`.
7. Fill in the report/slides with your real results: `python docs/build_report.py` and `python docs/build_slides.py`
   (they read `results/` and replace the placeholders with the actual numbers and figures).

If no Cars24 file is present the pipeline continues with CarDekho only and records the limitation in
`results/pipeline_summary.json`; the Streamlit app displays a warning. State this in your report.

## Project layout
```
config/config.json        all settings (paths, ranges, model options) - no hard-coded paths
data/raw|interim|processed|powerbi
src/autoinsight/
  data/        loader.py (dataset management), standardize.py (schema mapping), preprocessing.py (cleaning)
  features/    engineering.py  (shared by training AND prediction)
  eda/         analysis.py (figures), market.py (market/depreciation tables)
  models/      train.py, predict.py, validation.py
  evaluation/  metrics.py, plots.py
  explain/     shap_explain.py
  powerbi/     export.py
  pipeline.py  orchestration
app/streamlit_app.py      Streamlit UI
scripts/                  run_pipeline.py, inspect_dataset.py
tests/                    unit + integration tests
powerbi/                  DAX measures + build instructions
docs/                     dataset sources, report/slides builders, viva Q&A
models/ results/          created by the pipeline
```

## Method summary
- **Leakage control:** cleaning uses fixed domain rules (no dataset statistics); imputation, scaling and one-hot
  encoding are fitted inside a scikit-learn `Pipeline` on training folds only; the test split (20 %) is used only
  for the final report; the model is **selected by cross-validated RMSE on the training split**; price-derived
  columns (e.g. price segment) are never model inputs (enforced by a test).
- **Target:** trained on log(1+price) and evaluated on the rupee scale (MAE, RMSE, R², MAPE).
- **Tuning:** randomised search with K-fold CV (`config.model`).
- **Explainability:** SHAP values are in log-price units and are model explanations, not causal claims.
- **Training/prediction consistency:** both use `features/engineering.py`; a test asserts identical outputs.

## Known limitations
Listing prices ≠ sale prices; no condition/accident/service data; listing counts ≠ demand; duplicates of the same
physical car under different listings cannot be fully detected; reference year is fixed in config
(`reference_year`) so vehicle age is relative to it.
