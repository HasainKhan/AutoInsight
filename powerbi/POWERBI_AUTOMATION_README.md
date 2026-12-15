# Power BI automation integration

This folder is integrated into the existing AutoInsight-AI project.

## Run from the project root

```bash
pip install -r requirements.txt
pip install -r powerbi/automation_requirements.txt
python scripts/build_powerbi_assets.py --workbook data/raw/AutoInsight_PowerBI_Data.xlsx --output data/powerbi_generated
```

The generated assets are placed in `data/powerbi_generated`. Existing Power BI exports under `data/powerbi` are preserved. The script prepares datasets, DAX, theme and a report specification; it does not itself create a finished PBIX/PBIP report.
