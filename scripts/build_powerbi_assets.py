#!/usr/bin/env python3
"""Prepare AutoInsight AI workbook data and Power BI build assets.

Run:
    pip install pandas openpyxl
    python build_powerbi_assets.py --workbook AutoInsight_PowerBI_Data.xlsx --output powerbi_output

This prepares clean CSVs, a DAX measures file, a Power BI theme, and a five-page
visual specification. It does NOT fabricate a PBIX/PBIP file: final report
visual creation and validation require Power BI Desktop or a compatible PBIR
project template on Windows.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import pandas as pd

REQUIRED_SHEETS = [
    'fact_listings','dim_brand','dim_fuel','dim_source','dim_year','dim_location',
    'model_metrics','predictions_test','feature_importance','depreciation_by_age',
    'brand_retention','price_segments'
]

DAX = r'''// AutoInsight AI measures. Create a measure table named _Measures and add these.
Total Listings = COUNTROWS(fact_listings)
Average Listing Price = AVERAGE(fact_listings[price_inr])
Median Listing Price = MEDIAN(fact_listings[price_inr])
Average Listing Price (Lakh) = DIVIDE([Average Listing Price], 100000)
Median Listing Price (Lakh) = DIVIDE([Median Listing Price], 100000)
Average Vehicle Age = AVERAGE(fact_listings[vehicle_age])
Average KM Driven = AVERAGE(fact_listings[km_driven])
Brands Listed = DISTINCTCOUNT(fact_listings[brand])
Listing Share % = DIVIDE([Total Listings], CALCULATE([Total Listings], ALLSELECTED(fact_listings)))
Premium Listing Share % = DIVIDE(CALCULATE([Total Listings], fact_listings[is_premium_brand] = 1), [Total Listings])
Diesel Share % = DIVIDE(CALCULATE([Total Listings], fact_listings[fuel_type] = "Diesel"), [Total Listings])
Automatic Share % = DIVIDE(CALCULATE([Total Listings], fact_listings[transmission] = "Automatic"), [Total Listings])
Brand Rank by Listings = RANKX(ALLSELECTED(dim_brand[brand]), [Total Listings],, DESC, DENSE)
Price vs Overall Median % = VAR overall = CALCULATE([Median Listing Price], ALLSELECTED(dim_brand)) RETURN DIVIDE([Median Listing Price] - overall, overall)
Median Price 3-5 Yrs = CALCULATE([Median Listing Price], fact_listings[vehicle_age] >= 3, fact_listings[vehicle_age] <= 5)
Median Price 9-11 Yrs = CALCULATE([Median Listing Price], fact_listings[vehicle_age] >= 9, fact_listings[vehicle_age] <= 11)
Price Retention 9-11 vs 3-5 Yrs % = DIVIDE([Median Price 9-11 Yrs], [Median Price 3-5 Yrs])
Prediction Rows = COUNTROWS(predictions_test)
Avg Actual Price = AVERAGE(predictions_test[actual_price])
Avg Predicted Price = AVERAGE(predictions_test[predicted_price])
Mean Absolute Error (live) = AVERAGEX(predictions_test, ABS(predictions_test[residual]))
Mean Abs % Error (live) = AVERAGE(predictions_test[abs_pct_error]) / 100
'''

RELATIONSHIPS = [
    {'from_table':'dim_brand','from_column':'brand_id','to_table':'fact_listings','to_column':'brand_id','cardinality':'one-to-many','cross_filter':'single'},
    {'from_table':'dim_fuel','from_column':'fuel_id','to_table':'fact_listings','to_column':'fuel_id','cardinality':'one-to-many','cross_filter':'single'},
    {'from_table':'dim_source','from_column':'source_id','to_table':'fact_listings','to_column':'source_id','cardinality':'one-to-many','cross_filter':'single'},
    {'from_table':'dim_location','from_column':'location_id','to_table':'fact_listings','to_column':'location_id','cardinality':'one-to-many','cross_filter':'single'},
    {'from_table':'dim_year','from_column':'year','to_table':'fact_listings','to_column':'year','cardinality':'one-to-many','cross_filter':'single'},
]

PAGES = [
 {'page':'Market Overview','visuals':[
  {'type':'card','title':'Total Listings','field':'_Measures[Total Listings]'},
  {'type':'card','title':'Average Listing Price (Lakh)','field':'_Measures[Average Listing Price (Lakh)]'},
  {'type':'card','title':'Median Listing Price (Lakh)','field':'_Measures[Median Listing Price (Lakh)]'},
  {'type':'donut','title':'Listings by Fuel','legend':'dim_fuel[fuel_type]','values':'_Measures[Total Listings]'},
  {'type':'donut','title':'Top 10 Brands','legend':'dim_brand[brand]','values':'_Measures[Total Listings]','filter':{'field':'dim_brand[brand]','type':'Top N','count':10,'by':'_Measures[Total Listings]'}},
  {'type':'clusteredColumn','title':'Listings by Year','x':'dim_year[year]','y':'_Measures[Total Listings]'},
  {'type':'slicer','field':'dim_source[source]'}, {'type':'slicer','field':'dim_fuel[fuel_type]'}]},
 {'page':'Brand & Model','visuals':[
  {'type':'bar','title':'Listings by Brand','y':'dim_brand[brand]','x':'_Measures[Total Listings]'},
  {'type':'bar','title':'Average Price by Brand','y':'dim_brand[brand]','x':'_Measures[Average Listing Price (Lakh)]'},
  {'type':'column','title':'Listings by Price Segment','x':'fact_listings[price_segment]','y':'_Measures[Total Listings]'},
  {'type':'table','title':'Top 20 Models','columns':['fact_listings[model]','_Measures[Total Listings]'],'filter':{'field':'fact_listings[model]','type':'Top N','count':20,'by':'_Measures[Total Listings]'}}]},
 {'page':'Depreciation','visuals':[
  {'type':'line','title':'Median Price by Vehicle Age','x':'depreciation_by_age[vehicle_age]','y':'depreciation_by_age[median_price]'},
  {'type':'scatter','title':'Price vs Kilometres Driven','x':'fact_listings[km_driven]','y':'fact_listings[price_inr]','summarization':'Do not summarize'},
  {'type':'line','title':'Median Listing Price by Age and Fuel','x':'fact_listings[vehicle_age]','y':'_Measures[Median Listing Price (Lakh)]','legend':'fact_listings[fuel_type]'}]},
 {'page':'ML Performance','visuals':[
  {'type':'table','title':'Model Metrics','columns':['model_metrics[model]','model_metrics[test_mae]','model_metrics[test_rmse]','model_metrics[test_r2]','model_metrics[test_mape_pct]']},
  {'type':'clusteredColumn','title':'MAE vs RMSE','x':'model_metrics[model]','y':['model_metrics[test_mae]','model_metrics[test_rmse]']},
  {'type':'scatter','title':'Actual vs Predicted Price','x':'predictions_test[actual_price]','y':'predictions_test[predicted_price]','summarization':'Do not summarize'},
  {'type':'bar','title':'Feature Importance','y':'feature_importance[feature]','x':'feature_importance[importance]'},
  {'type':'slicer','field':'feature_importance[method]'}]},
 {'page':'Market Intelligence','visuals':[
  {'type':'column','title':'Listings by Price Segment','x':'price_segments[price_segment]','y':'price_segments[listings]'},
  {'type':'bar','title':'Listings by Location','y':'dim_location[location]','x':'_Measures[Total Listings]'},
  {'type':'table','title':'Source Comparison','columns':['dim_source[source]','_Measures[Total Listings]','_Measures[Average Listing Price (Lakh)]','_Measures[Median Listing Price (Lakh)]']}]}
]

THEME = {
 "name":"AutoInsight AI",
 "dataColors":["#2563EB","#0F766E","#F59E0B","#7C3AED","#DB2777","#0891B2","#65A30D","#EA580C"],
 "background":"#FFFFFF","foreground":"#172033","tableAccent":"#2563EB",
 "visualStyles":{"*":{"*":{"title":[{"show":True,"fontFamily":"Aptos Display","fontSize":13,"color":{"solid":{"color":"#172033"}}}],"background":[{"show":True,"color":{"solid":{"color":"#FFFFFF"}},"transparency":0}]}}}
}

def safe_sheet_name(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9_ -]', '_', name).strip().replace(' ', '_')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workbook',required=True,help='Path to AutoInsight_PowerBI_Data.xlsx')
    ap.add_argument('--output',default='powerbi_output')
    args=ap.parse_args()
    workbook=Path(args.workbook).expanduser().resolve()
    out=Path(args.output).expanduser().resolve()
    if not workbook.exists(): raise SystemExit(f'Workbook not found: {workbook}')
    out.mkdir(parents=True,exist_ok=True)
    xls=pd.ExcelFile(workbook)
    missing=[s for s in REQUIRED_SHEETS if s not in xls.sheet_names]
    if missing: raise SystemExit('Missing required worksheets: '+', '.join(missing))
    inventory=[]
    for sheet in REQUIRED_SHEETS:
        df=pd.read_excel(workbook,sheet_name=sheet)
        # Normalize column names without changing the original semantic names.
        df.columns=[str(c).strip() for c in df.columns]
        csv_path=out/f'{safe_sheet_name(sheet)}.csv'
        df.to_csv(csv_path,index=False,encoding='utf-8-sig')
        inventory.append({'table':sheet,'rows':int(len(df)),'columns':list(df.columns),'csv':csv_path.name})
    (out/'DAX_MEASURES.dax').write_text(DAX,encoding='utf-8')
    (out/'relationships.json').write_text(json.dumps(RELATIONSHIPS,indent=2),encoding='utf-8')
    (out/'report_specification.json').write_text(json.dumps({'report':'AutoInsight AI','pages':PAGES},indent=2),encoding='utf-8')
    (out/'AutoInsight_Theme.json').write_text(json.dumps(THEME,indent=2),encoding='utf-8')
    (out/'data_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    readme='''# AutoInsight AI – Power BI assets\n\nGenerated by `build_powerbi_assets.py`.\n\n## Import data\n1. Open Power BI Desktop.\n2. Get Data → Text/CSV and import each CSV in this folder.\n3. Set `price_inr`, `km_driven`, `actual_price`, `predicted_price`, and metric columns to numeric types.\n4. Create the relationships listed in `relationships.json` (single direction, dimension to fact).\n5. Create a `_Measures` table and add measures from `DAX_MEASURES.dax`.\n6. Import `AutoInsight_Theme.json` from View → Themes → Browse for themes.\n7. Use `report_specification.json` as the exact five-page visual/field/filter build specification.\n\n## Important\nThis generator creates clean data assets and the full visual specification; it does not create a PBIX/PBIP report file. Power BI Desktop is required to author, render, and validate the report.\n'''
    (out/'README_POWERBI.md').write_text(readme,encoding='utf-8')
    print(f'Created {len(inventory)} CSV tables and Power BI assets in: {out}')
    for x in inventory: print(f"  {x['table']}: {x['rows']:,} rows")

if __name__=='__main__': main()
