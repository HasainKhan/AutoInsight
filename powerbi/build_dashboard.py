#!/usr/bin/env python3
"""
AutoInsight - Power BI dashboard generator
==========================================
Builds a complete Power BI Project (.pbip) with:
  * a semantic model (TMDL): 12 tables loaded from your Excel file, 6 relationships,
    and the DAX measures (Average KM Driven is intentionally NOT included)
  * a 5-page report (PBIR): Market Overview, Brand & Model, Depreciation,
    ML Performance, Market Intelligence - exactly the visuals from your Stage 1-5 list

Usage (Windows):
    python build_dashboard.py "C:\\Users\\you\\Downloads\\AutoInsight_PowerBI_Data.xlsx"

Then double-click  AutoInsight_PBIP\\AutoInsight.pbip  and press Home > Refresh.

Needs: Python 3.8+ and openpyxl (pip install openpyxl). Nothing else.
NOTE: generated without access to Power BI Desktop, so it is untested there.
"""
import argparse
import json
import sys
import uuid
from pathlib import Path

from openpyxl import load_workbook

NAME = "AutoInsight"
NS = uuid.UUID("6f1c2d3e-0000-4000-8000-00000000a1a1")


def guid(key):
    return str(uuid.uuid5(NS, key))


# --------------------------------------------------------------------------- #
# 1. Semantic model
# --------------------------------------------------------------------------- #
SEGMENT_ORDER = ["Budget (<3L)", "Economy (3-6L)", "Mid (6-10L)", "Upper-mid (10-20L)", "Premium (>20L)"]

# columns that must NOT be auto-summed ("Don't summarize")
NO_SUM = {
    "fact_listings": {"listing_id", "brand_id", "fuel_id", "source_id", "location_id", "year", "owner", "price_inr",
                      "km_driven", "vehicle_age", "km_per_year", "mileage_kmpl", "engine_cc", "max_power_bhp",
                      "seats", "is_price_outlier", "is_km_outlier", "is_premium_brand"},
    "dim_brand": {"brand_id", "is_premium_brand"},
    "dim_fuel": {"fuel_id"},
    "dim_source": {"source_id"},
    "dim_year": {"year"},
    "dim_location": {"location_id"},
    "predictions_test": {"listing_id", "vehicle_age", "actual_price", "predicted_price", "residual", "abs_pct_error"},
    "depreciation_by_age": {"vehicle_age"},
}

RELATIONSHIPS = [  # (many table.col, one table.col)
    ("fact_listings", "brand_id", "dim_brand", "brand_id"),
    ("fact_listings", "fuel_id", "dim_fuel", "fuel_id"),
    ("fact_listings", "source_id", "dim_source", "source_id"),
    ("fact_listings", "location_id", "dim_location", "location_id"),
    ("fact_listings", "year", "dim_year", "year"),
    ("predictions_test", "brand", "dim_brand", "brand"),
]

# (name, expression, format)
MEASURES = [
    ("Total Listings", "COUNTROWS ( fact_listings )", "#,0"),
    ("Average Listing Price", "AVERAGE ( fact_listings[price_inr] )", "#,0"),
    ("Median Listing Price", "MEDIAN ( fact_listings[price_inr] )", "#,0"),
    ("Average Listing Price (Lakh)", "DIVIDE ( [Average Listing Price], 100000 )", "0.00"),
    ("Median Listing Price (Lakh)", "DIVIDE ( [Median Listing Price], 100000 )", "0.00"),
    ("Average Vehicle Age", "AVERAGE ( fact_listings[vehicle_age] )", "0.0"),
    ("Brands Listed", "DISTINCTCOUNT ( fact_listings[brand] )", "0"),
    ("Listing Share %", "DIVIDE ( [Total Listings], CALCULATE ( [Total Listings], ALLSELECTED ( fact_listings ) ) )", "0.0%"),
    ("Premium Listing Share %", "DIVIDE ( CALCULATE ( [Total Listings], fact_listings[is_premium_brand] = 1 ), [Total Listings] )", "0.0%"),
    ("Diesel Share %", "DIVIDE ( CALCULATE ( [Total Listings], fact_listings[fuel_type] = \"Diesel\" ), [Total Listings] )", "0.0%"),
    ("Automatic Share %", "DIVIDE ( CALCULATE ( [Total Listings], fact_listings[transmission] = \"Automatic\" ), [Total Listings] )", "0.0%"),
    ("Brand Rank by Listings", "RANKX ( ALLSELECTED ( dim_brand[brand] ), [Total Listings], , DESC, DENSE )", "0"),
    ("Median Price 3-5 Yrs", "CALCULATE ( [Median Listing Price], fact_listings[vehicle_age] >= 3, fact_listings[vehicle_age] <= 5 )", "#,0"),
    ("Median Price 9-11 Yrs", "CALCULATE ( [Median Listing Price], fact_listings[vehicle_age] >= 9, fact_listings[vehicle_age] <= 11 )", "#,0"),
    ("Price Retention 9-11 vs 3-5 Yrs %", "DIVIDE ( [Median Price 9-11 Yrs], [Median Price 3-5 Yrs] )", "0.0%"),
    ("Prediction Rows", "COUNTROWS ( predictions_test )", "#,0"),
    ("Avg Actual Price", "AVERAGE ( predictions_test[actual_price] )", "#,0"),
    ("Avg Predicted Price", "AVERAGE ( predictions_test[predicted_price] )", "#,0"),
    ("Mean Absolute Error (live)", "AVERAGEX ( predictions_test, ABS ( predictions_test[residual] ) )", "#,0"),
    ("Mean Abs % Error (live)", "AVERAGE ( predictions_test[abs_pct_error] ) / 100", "0.0%"),
]


def infer_types(xlsx):
    """Return {sheet: [(column, tmdl_type, m_type)]} by scanning every cell."""
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    out = {}
    for ws in wb:
        rows = ws.iter_rows(values_only=True)
        header = next(rows)
        kinds = [set() for _ in header]
        for r in rows:
            for i, v in enumerate(r[: len(header)]):
                if v is not None:
                    kinds[i].add(type(v).__name__)
        cols = []
        for h, k in zip(header, kinds):
            if not k or k & {"str"}:
                cols.append((h, "string", "type text"))
            elif k <= {"int", "bool"}:
                cols.append((h, "int64", "Int64.Type"))
            else:
                cols.append((h, "double", "type number"))
        out[ws.title] = cols
    return out


def tmdl_table(name, cols):
    L = [f"table {name}", f"\tlineageTag: {guid('t:' + name)}", ""]
    has_seg = any(c[0] == "price_segment" for c in cols)
    for c, dt, _ in cols:
        L.append(f"\tcolumn {c}")
        L.append(f"\t\tdataType: {dt}")
        if dt == "int64":
            L.append("\t\tformatString: 0")
        if c in NO_SUM.get(name, set()) or dt == "string":
            L.append("\t\tsummarizeBy: none")
        if c == "price_segment" and has_seg:
            L.append("\t\tsortByColumn: price_segment_order")
        L.append(f"\t\tsourceColumn: {c}")
        L.append(f"\t\tlineageTag: {guid(f'c:{name}.{c}')}")
        L.append("")
    if has_seg:
        L += ["\tcolumn price_segment_order", "\t\tdataType: int64", "\t\tformatString: 0", "\t\tisHidden",
              "\t\tsummarizeBy: none", "\t\tsourceColumn: price_segment_order",
              f"\t\tlineageTag: {guid(f'c:{name}.price_segment_order')}", ""]
    typed = ", ".join(f'{{"{c}", {mt}}}' for c, _, mt in cols)
    seg = ", ".join(f'"{s}"' for s in SEGMENT_ORDER)
    M = [
        "let",
        '\tSource = Excel.Workbook(File.Contents(ExcelFilePath), true, true),',
        f'\tSheet = Source{{[Item="{name}", Kind="Sheet"]}}[Data],',
        f"\tTyped = Table.TransformColumnTypes(Sheet, {{{typed}}})" + ("," if has_seg else ""),
    ]
    if has_seg:
        M.append(f'\tOrdered = Table.AddColumn(Typed, "price_segment_order", each List.PositionOf({{{seg}}}, [price_segment]) + 1, Int64.Type)')
    M += ["in", "\t" + ("Ordered" if has_seg else "Typed")]
    L.append(f"\tpartition {name} = m")
    L.append("\t\tmode: import")
    L.append("\t\tsource =")
    for line in M:
        L.append("\t\t\t\t" + line)
    L.append("")
    return "\n".join(L)


def tmdl_measures_table():
    L = ["table _Measures", f"\tlineageTag: {guid('t:_Measures')}", ""]
    for n, expr, fmt in MEASURES:
        L.append(f"\tmeasure '{n}' = {expr}")
        L.append(f"\t\tformatString: {fmt}")
        L.append(f"\t\tlineageTag: {guid('m:' + n)}")
        L.append("")
    L += ["\tcolumn Value", "\t\tdataType: int64", "\t\tisHidden", "\t\tsummarizeBy: none",
          "\t\tsourceColumn: Value", f"\t\tlineageTag: {guid('c:_Measures.Value')}", "",
          "\tpartition _Measures = m", "\t\tmode: import",
          "\t\tsource = #table(type table [Value = Int64.Type], {{1}})", ""]
    return "\n".join(L)


def write_model(root, xlsx_in_model, types):
    sm = root / f"{NAME}.SemanticModel"
    d = sm / "definition"
    (d / "tables").mkdir(parents=True, exist_ok=True)
    (sm / "definition.pbism").write_text(json.dumps({"version": "4.0", "settings": {}}, indent=2))
    (d / "database.tmdl").write_text("database\n\tcompatibilityLevel: 1567\n")
    names = ["_Measures"] + list(types)
    model = ["model Model", "\tculture: en-US", "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
             "\tsourceQueryCulture: en-US", "", "ref expression ExcelFilePath", ""]
    model += [f"ref table {n}" for n in names]
    (d / "model.tmdl").write_text("\n".join(model) + "\n")
    esc = xlsx_in_model.replace('"', '""')
    (d / "expressions.tmdl").write_text(
        f'expression ExcelFilePath = "{esc}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n'
        f"\tlineageTag: {guid('expr')}\n")
    rel = []
    for mt, mc, ot, oc in RELATIONSHIPS:
        rel += [f"relationship {guid(f'r:{mt}.{mc}>{ot}.{oc}')}", f"\tfromColumn: {mt}.{mc}", f"\ttoColumn: {ot}.{oc}", ""]
    (d / "relationships.tmdl").write_text("\n".join(rel))
    (d / "tables" / "_Measures.tmdl").write_text(tmdl_measures_table())
    for t, cols in types.items():
        (d / "tables" / f"{t}.tmdl").write_text(tmdl_table(t, cols))


# --------------------------------------------------------------------------- #
# 2. Report (PBIR)
# --------------------------------------------------------------------------- #
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition"


def lit(s):
    return {"expr": {"Literal": {"Value": s}}}


def Col(t, p):
    return {"Column": {"Expression": {"SourceRef": {"Entity": t}}, "Property": p}}


def Mea(p):
    return {"Measure": {"Expression": {"SourceRef": {"Entity": "_Measures"}}, "Property": p}}


def Agg(t, p, fn=0):  # 0 = Sum
    return {"Aggregation": {"Expression": Col(t, p), "Function": fn}}


def proj(field):
    if "Measure" in field:
        e = field["Measure"]
        ref = f'{e["Expression"]["SourceRef"]["Entity"]}.{e["Property"]}'
        return {"field": field, "queryRef": ref, "nativeQueryRef": e["Property"]}
    if "Aggregation" in field:
        c = field["Aggregation"]["Expression"]["Column"]
        t, p = c["Expression"]["SourceRef"]["Entity"], c["Property"]
        return {"field": field, "queryRef": f"Sum({t}.{p})", "nativeQueryRef": f"Sum of {p}"}
    c = field["Column"]
    t, p = c["Expression"]["SourceRef"]["Entity"], c["Property"]
    return {"field": field, "queryRef": f"{t}.{p}", "nativeQueryRef": p}


def topn_filter(name, table, prop, measure, n):
    return {
        "name": name, "type": "TopN", "howCreated": "User", "field": Col(table, prop),
        "filter": {
            "Version": 2,
            "From": [
                {"Name": "subquery", "Type": 2, "Expression": {"Subquery": {"Query": {
                    "Version": 2,
                    "From": [{"Name": "d", "Entity": table, "Type": 0}, {"Name": "m", "Entity": "_Measures", "Type": 0}],
                    "Select": [{"Column": {"Expression": {"SourceRef": {"Source": "d"}}, "Property": prop}, "Name": "field"}],
                    "OrderBy": [{"Direction": 2, "Expression": {"Measure": {"Expression": {"SourceRef": {"Source": "m"}}, "Property": measure}}}],
                    "Top": n}}}},
                {"Name": "d", "Entity": table, "Type": 0},
            ],
            "Where": [{"Condition": {"In": {
                "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "d"}}, "Property": prop}}],
                "Table": {"SourceRef": {"Source": "subquery"}}}}}],
        },
    }


def select_filter(name, table, prop, value):
    return {
        "name": name, "type": "Categorical", "howCreated": "User", "field": Col(table, prop),
        "filter": {"Version": 2, "From": [{"Name": "s", "Entity": table, "Type": 0}],
                   "Where": [{"Condition": {"In": {
                       "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "s"}}, "Property": prop}}],
                       "Values": [[{"Literal": {"Value": "'" + value.replace("'", "''") + "'"}}]]}}}]},
    }


class Visual:
    def __init__(self, vtype, title, x, y, w, h, roles, sort=None, filters=None, objects=None):
        self.vtype, self.title, self.pos = vtype, title, (x, y, w, h)
        self.roles, self.sort, self.filters, self.objects = roles, sort, filters or [], objects

    def to_json(self, name, z):
        x, y, w, h = self.pos
        query = {"queryState": {r: {"projections": [proj(f) for f in fs]} for r, fs in self.roles.items()}}
        if self.sort:
            field, direction = self.sort
            query["sortDefinition"] = {"sort": [{"field": field, "direction": direction}], "isDefaultSort": False}
        vis = {"visualType": self.vtype, "query": query}
        if self.objects:
            vis["objects"] = self.objects
        vis["visualContainerObjects"] = {"title": [{"properties": {"show": lit("true"), "text": lit(f"'{self.title}'")}}]}
        vis["drillFilterOtherVisuals"] = True
        out = {"$schema": f"{SCHEMA}/visualContainer/1.8.0/schema.json", "name": name,
               "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z},
               "visual": vis}
        if self.filters:
            out["filterConfig"] = {"filters": self.filters}
        return out


def card(title, measure, x, y, w=240, h=110):
    return Visual("card", title, x, y, w, h, {"Values": [Mea(measure)]})


def slicer(title, table, prop, x, y, w, h, objects=None, filters=None):
    return Visual("slicer", title, x, y, w, h, {"Values": [Col(table, prop)]}, objects=objects, filters=filters)


DESC, ASC = "Descending", "Ascending"
TL = "Total Listings"
AVG = "Average Listing Price (Lakh)"
MED = "Median Listing Price (Lakh)"


def build_pages():
    p1 = ("Market Overview", [
        card("Total Listings", TL, 20, 20),
        card("Average Listing Price (Lakh)", AVG, 280, 20),
        card("Median Listing Price (Lakh)", MED, 540, 20),
        slicer("Source", "dim_source", "source", 800, 20, 220, 130),
        slicer("Fuel type", "dim_fuel", "fuel_type", 1040, 20, 220, 130),
        Visual("donutChart", "Listings by Fuel Type", 20, 170, 400, 530,
               {"Category": [Col("dim_fuel", "fuel_type")], "Y": [Mea(TL)]}),
        Visual("donutChart", "Top 10 Brands by Listings", 440, 170, 420, 530,
               {"Category": [Col("dim_brand", "brand")], "Y": [Mea(TL)]},
               filters=[topn_filter("topbrand", "dim_brand", "brand", TL, 10)]),
        Visual("clusteredColumnChart", "Listings by Manufacturing Year", 880, 170, 380, 530,
               {"Category": [Col("dim_year", "year")], "Y": [Mea(TL)]}, sort=(Col("dim_year", "year"), ASC)),
    ])
    p2 = ("Brand & Model", [
        Visual("clusteredBarChart", "Listings by Brand", 20, 20, 620, 340,
               {"Category": [Col("dim_brand", "brand")], "Y": [Mea(TL)]}, sort=(Mea(TL), DESC)),
        Visual("clusteredBarChart", "Average Price by Brand (Lakh)", 660, 20, 600, 340,
               {"Category": [Col("dim_brand", "brand")], "Y": [Mea(AVG)]}, sort=(Mea(AVG), DESC)),
        Visual("clusteredColumnChart", "Listings by Price Segment", 20, 380, 620, 320,
               {"Category": [Col("fact_listings", "price_segment")], "Y": [Mea(TL)]},
               sort=(Col("fact_listings", "price_segment"), ASC)),
        Visual("tableEx", "Top 20 Models by Listings", 660, 380, 600, 320,
               {"Values": [Col("fact_listings", "model"), Mea(TL)]}, sort=(Mea(TL), DESC),
               filters=[topn_filter("topmodel", "fact_listings", "model", TL, 20)]),
    ])
    p3 = ("Depreciation", [
        Visual("lineChart", "Median Price by Vehicle Age", 20, 20, 620, 340,
               {"Category": [Col("depreciation_by_age", "vehicle_age")], "Y": [Agg("depreciation_by_age", "median_price")]}),
        Visual("scatterChart", "KM Driven vs Price", 660, 20, 600, 340,
               {"Category": [Col("fact_listings", "listing_id")], "X": [Col("fact_listings", "km_driven")],
                "Y": [Col("fact_listings", "price_inr")]}),
        Visual("lineChart", "Median Price (Lakh) by Age and Fuel Type", 20, 380, 1240, 320,
               {"Category": [Col("fact_listings", "vehicle_age")], "Y": [Mea(MED)],
                "Series": [Col("fact_listings", "fuel_type")]}),
    ])
    p4 = ("ML Performance", [
        Visual("tableEx", "Model Metrics", 20, 20, 820, 200,
               {"Values": [Col("model_metrics", c) for c in ("model", "test_mae", "test_rmse", "test_r2", "test_mape_pct")]}),
        slicer("Importance method", "feature_importance", "method", 860, 20, 400, 200,
               objects={"selection": [{"properties": {"singleSelect": lit("true")}}]},
               filters=[select_filter("method1", "feature_importance", "method", "permutation (increase in MAE, INR)")]),
        Visual("clusteredColumnChart", "Test MAE and RMSE by Model", 20, 240, 410, 460,
               {"Category": [Col("model_metrics", "model")],
                "Y": [Agg("model_metrics", "test_mae"), Agg("model_metrics", "test_rmse")]}),
        Visual("scatterChart", "Actual vs Predicted Price", 450, 240, 400, 460,
               {"Category": [Col("predictions_test", "listing_id")], "X": [Col("predictions_test", "actual_price")],
                "Y": [Col("predictions_test", "predicted_price")]}),
        Visual("clusteredBarChart", "Feature Importance", 870, 240, 390, 460,
               {"Category": [Col("feature_importance", "feature")], "Y": [Agg("feature_importance", "importance")]},
               sort=(Agg("feature_importance", "importance"), DESC)),
    ])
    p5 = ("Market Intelligence", [
        Visual("clusteredColumnChart", "Listings by Price Segment", 20, 20, 620, 340,
               {"Category": [Col("price_segments", "price_segment")], "Y": [Agg("price_segments", "listings")]},
               sort=(Col("price_segments", "price_segment"), ASC)),
        Visual("clusteredBarChart", "Listings by Location", 660, 20, 600, 340,
               {"Category": [Col("dim_location", "location")], "Y": [Mea(TL)]}, sort=(Mea(TL), DESC)),
        Visual("tableEx", "Source Comparison", 20, 380, 1240, 320,
               {"Values": [Col("dim_source", "source"), Mea(TL), Mea(AVG), Mea(MED)]}),
    ])
    return [p1, p2, p3, p4, p5]


def write_report(root):
    rp = root / f"{NAME}.Report"
    d = rp / "definition"
    (d / "pages").mkdir(parents=True, exist_ok=True)
    (rp / "definition.pbir").write_text(json.dumps(
        {"version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}}, indent=2))
    (d / "version.json").write_text(json.dumps(
        {"$schema": f"{SCHEMA}/versionMetadata/1.0.0/schema.json", "version": "2.0.0"}, indent=2))
    (d / "report.json").write_text(json.dumps({
        "$schema": f"{SCHEMA}/report/2.0.0/schema.json",
        "themeCollection": {"baseTheme": {"name": "CY24SU10", "type": "SharedResources",
                                          "reportVersionAtImport": {"visual": "1.8.0", "report": "2.0.0", "page": "1.3.0"}}},
        "layoutOptimization": "None"}, indent=2))
    pages = build_pages()
    ids = [f"page{i + 1}" for i in range(len(pages))]
    (d / "pages" / "pages.json").write_text(json.dumps(
        {"$schema": f"{SCHEMA}/pagesMetadata/1.0.0/schema.json", "pageOrder": ids, "activePageName": ids[0]}, indent=2))
    n_vis = 0
    for pid, (title, visuals) in zip(ids, pages):
        pd_ = d / "pages" / pid
        (pd_ / "visuals").mkdir(parents=True, exist_ok=True)
        (pd_ / "page.json").write_text(json.dumps(
            {"$schema": f"{SCHEMA}/page/1.3.0/schema.json", "name": pid, "displayName": title,
             "displayOption": "FitToPage", "height": 720, "width": 1280}, indent=2))
        for i, v in enumerate(visuals, 1):
            vn = f"{pid}v{i:02d}"
            (pd_ / "visuals" / vn).mkdir(exist_ok=True)
            (pd_ / "visuals" / vn / "visual.json").write_text(json.dumps(v.to_json(vn, i), indent=2))
            n_vis += 1
    return len(pages), n_vis


def main():
    ap = argparse.ArgumentParser(description="Generate the AutoInsight Power BI project")
    ap.add_argument("xlsx", help="path to AutoInsight_PowerBI_Data.xlsx")
    ap.add_argument("--out", default="AutoInsight_PBIP", help="output folder")
    ap.add_argument("--model-path", help="path to store inside the model (defaults to the absolute xlsx path)")
    a = ap.parse_args()
    xlsx = Path(a.xlsx).expanduser()
    if not xlsx.exists():
        sys.exit(f"File not found: {xlsx}")
    types = infer_types(xlsx)
    need = {"fact_listings", "dim_brand", "dim_fuel", "dim_source", "dim_year", "dim_location", "model_metrics",
            "predictions_test", "feature_importance", "depreciation_by_age", "price_segments"}
    missing = need - set(types)
    if missing:
        sys.exit(f"Missing sheets in workbook: {sorted(missing)}")
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{NAME}.pbip").write_text(json.dumps(
        {"version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}], "settings": {"enableAutoRecovery": True}}, indent=2))
    write_model(root, a.model_path or str(xlsx.resolve()), types)
    pages, visuals = write_report(root)
    print(f"Done: {pages} pages, {visuals} visuals, {len(types) + 1} tables -> {root.resolve()}")
    print(f"Open {root / (NAME + '.pbip')} in Power BI Desktop, then click Home > Refresh.")


if __name__ == "__main__":
    main()
