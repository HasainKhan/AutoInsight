# Open the generated dashboard (Windows, Power BI Desktop)

1. Edit `AutoInsight_PBIP/AutoInsight.SemanticModel/definition/expressions.tmdl` and set the path in quotes
   to the full path of `AutoInsight_PowerBI_Data.xlsx` (the copy in this folder is fine).
   Or regenerate with the correct path automatically:
       pip install openpyxl
       python build_dashboard.py AutoInsight_PowerBI_Data.xlsx
2. Double-click `AutoInsight_PBIP/AutoInsight.pbip`, then Home > Refresh. Save with Ctrl+S.

Not tested in Power BI Desktop. If it won't open, enable File > Options > Preview features:
Power BI Project (.pbip), TMDL, PBIR.
