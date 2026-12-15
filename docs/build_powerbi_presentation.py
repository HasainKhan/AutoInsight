#!/usr/bin/env python
"""Power BI project presentation (instructor's 13-section structure, 15 slides).
Numbers are computed from data/processed/listings_features.csv and results/ - re-run after your final pipeline run.
Usage: python docs/build_powerbi_presentation.py"""
import json
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
# ---- edit for your title slide ----
TEAM = [("Hasain khan M", "[USN / ID]"), ("Korrapati Rishikiran", "[USN / ID]")]
GUIDE = "Ms. Sumana"
DEPT, COLLEGE, YEAR = "School of Computer Application (MCA)", "[College name]", "[Academic year]"
TITLE = "AutoInsight AI: Automobile Market Analytics and Used-Car Price Dashboard"

NAVY, TEAL, AMBER = RGBColor(0x0B, 0x25, 0x45), RGBColor(0x13, 0x8D, 0x90), RGBColor(0xE8, 0x9F, 0x2C)
DARK, GREY, LIGHT, WHITE = RGBColor(0x22, 0x2B, 0x38), RGBColor(0x6B, 0x75, 0x84), RGBColor(0xF1, 0xF5, 0xF9), RGBColor(255, 255, 255)

# ---------------- real numbers ----------------
df = pd.read_csv(ROOT / "data/processed/listings_features.csv")
clean = json.loads((ROOT / "results/cleaning_report.json").read_text())
metrics = json.loads((ROOT / "results/metrics.json").read_text())
best = next(r for r in metrics["comparison"] if r["model"] == metrics["best_model"])
N = len(df)
L = lambda v: f"₹{v / 1e5:.1f}L"
brand = df.groupby("brand").size().sort_values(ascending=False)
share = (brand / N * 100)
age_med = df.groupby("vehicle_age")["price_inr"].median()
trans = df.groupby("transmission")["price_inr"].agg(["size", "median"])
owner = df[df["owner"].between(1, 4)].groupby("owner")["price_inr"].agg(["size", "median"])
body = df.dropna(subset=["body_type"]).groupby("body_type")["price_inr"].agg(["size", "median"])
src = df.groupby("source")["price_inr"].agg(["size", "median"])
seg = df["price_segment"].value_counts(normalize=True) * 100
fuel = df["fuel_type"].value_counts(normalize=True) * 100
RAW_ROWS = clean["rows_in"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
state = {"n": 0}


def tb(slide, x, y, w, h, text, size=16, bold=False, color=DARK, align=None, anchor=None, font="Calibri"):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    if anchor: tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = t
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, font
        if align: p.alignment = align
    return box


def bullets(slide, items, x, y, w, h, size=17, gap=8):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        level = 0
        if isinstance(it, tuple): it, level = it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run(); r.text = it
        r.font.size = Pt(size - 2 * level); r.font.name = "Calibri"
        r.font.color.rgb = DARK if level == 0 else GREY
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(285750 + level * 285750)); pPr.set("indent", "-285750")
        bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•" if level == 0 else "–")
    return box


def new_slide(title, notes, section=None):
    s = prs.slides.add_slide(BLANK); state["n"] += 1
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.22), prs.slide_height)
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    tb(s, 0.65, 0.35, 12.0, 0.8, title, size=30, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(1.18), Inches(1.4), Inches(0.06))
    ln.fill.solid(); ln.fill.fore_color.rgb = TEAL; ln.line.fill.background()
    tb(s, 0.7, 7.02, 9, 0.35, f"AutoInsight AI  |  Power BI Project", size=11, color=GREY)
    tb(s, 11.9, 7.02, 1.0, 0.35, str(state["n"]), size=11, color=GREY, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def placeholder(slide, x, y, w, h, label):
    r = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.adjustments[0] = 0.04
    r.fill.solid(); r.fill.fore_color.rgb = LIGHT
    r.line.color.rgb = TEAL; r.line.width = Pt(1.75); r.line.dash_style = MSO_LINE.DASH
    tf = r.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    run = p.add_run(); run.text = label
    run.font.size, run.font.color.rgb, run.font.name = Pt(14), GREY, "Calibri"


def table(slide, rows, x, y, w, col_w, size=14, row_h=0.5, header=True):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    t = shp.table
    tblPr = shp._element.graphic.graphicData.tbl.tblPr
    for a in ("bandRow", "firstRow"): tblPr.set(a, "0")
    for j, cw in enumerate(col_w): t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ""
            c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]; r = p.add_run(); r.text = str(val)
            r.font.size, r.font.name = Pt(size), "Calibri"
            c.fill.solid()
            if header and i == 0:
                c.fill.fore_color.rgb = NAVY; r.font.color.rgb = WHITE; r.font.bold = True
            else:
                c.fill.fore_color.rgb = LIGHT if i % 2 else WHITE; r.font.color.rgb = DARK
    return t


def style_chart(chart, title, colors, size=12, labels=True, fmt='0.0', legend=False):
    chart.has_title = True; chart.chart_title.text_frame.text = title
    chart.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    chart.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    chart.has_legend = legend
    chart.font.size = Pt(size); chart.font.name = "Calibri"
    va = chart.value_axis; va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0); va.format.line.fill.background()
    chart.category_axis.format.line.color.rgb = GREY
    plot = chart.plots[0]
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels; dl.number_format = fmt; dl.number_format_is_linked = False; dl.font.size = Pt(size)
    for i, s in enumerate(plot.series):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = colors[i % len(colors)]


# ================= 1. Title =================
s = prs.slides.add_slide(BLANK); state["n"] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.0), Inches(1.6), Inches(0.08)); acc.fill.solid(); acc.fill.fore_color.rgb = AMBER; acc.line.fill.background()
tb(s, 0.8, 0.8, 9, 0.5, "POWER BI PROJECT PRESENTATION", size=16, bold=True, color=AMBER)
tb(s, 0.8, 2.25, 11.5, 1.8, TITLE, size=38, bold=True, color=WHITE)
tb(s, 0.8, 4.2, 11, 2.8, [n for n, _ in TEAM],
   size=24, color=RGBColor(0xDC, 0xE6, 0xF2))
s.notes_slide.notes_text_frame.text = ("Introduce yourselves, the project title and your guide. One sentence: 'My project analyses used-car listings from "
                                      "CarDekho and Cars24 with Power BI to understand prices and depreciation.' Fill in college name and academic year first.")

# ================= 2. Introduction =================
s = new_slide("Project Introduction", "What: a Power BI analytics project on used-car listings. Why: buying/selling a used car is hard because prices vary with age, "
              "mileage, fuel, brand, owners. Business problem: no single clean view to judge asking prices and depreciation. Mention it also has an ML price model as a supporting part.")
cards = [("What is it about?", f"A Power BI analytics solution over {N:,} used-car listings from two Indian platforms (CarDekho and Cars24), "
          "with a supporting machine-learning model that estimates listing prices."),
         ("Why this project?", "Used-car prices depend on age, kilometres, fuel, transmission, brand and ownership. Raw listing files are hard to compare "
          "by eye, and the two platforms use different formats."),
         ("Business problem solved", "Gives buyers, dealers and analysts one interactive view of prices, brand mix and depreciation to benchmark an asking price.")]
for i, (h, b) in enumerate(cards):
    x = 0.7 + i * 4.1
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.6), Inches(3.85), Inches(4.9)); card.adjustments[0] = 0.04
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT; card.line.fill.background()
    top = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.6), Inches(3.85), Inches(0.09)); top.fill.solid(); top.fill.fore_color.rgb = [TEAL, AMBER, NAVY][i]; top.line.fill.background()
    tb(s, x + 0.25, 1.9, 3.4, 0.6, h, size=21, bold=True, color=NAVY)
    tb(s, x + 0.25, 2.6, 3.4, 3.7, b, size=17)

# ================= 3. Problem statement =================
s = new_slide("Problem Statement", "Explain that today people compare cars manually across portals or spreadsheets. Our two datasets themselves prove the problem: different "
              "column names, location formats and duplicate rows. Visualisation is needed because 15,000 rows cannot be read - patterns across age, fuel and brand only show up in charts with filters.")
tb(s, 0.7, 1.5, 6, 0.5, "Problem with the existing process", size=20, bold=True, color=TEAL)
bullets(s, ["Prices compared manually, listing by listing, across portals", f"Two sources, two formats: different columns, location codes vs cities, {clean['duplicates_removed']:,} duplicate rows in one file",
            "No quick way to see depreciation, brand mix or fair price range", "Spreadsheet tables hide trends"], 0.7, 2.05, 6.0, 4.6, size=17)
tb(s, 7.1, 1.5, 5.6, 0.5, "Who faces this problem?", size=20, bold=True, color=TEAL)
bullets(s, ["Used-car buyers judging an asking price", "Dealerships deciding what to stock and how to price", "Market analysts tracking brand and segment trends"], 7.1, 2.05, 5.6, 2.3, size=17)
tb(s, 7.1, 4.25, 5.6, 0.5, "Why is data visualisation required?", size=20, bold=True, color=TEAL)
bullets(s, ["Reveals patterns in thousands of rows at a glance", "Slicers let each user explore their own question"], 7.1, 4.8, 5.6, 1.8, size=17)

# ================= 4. Objectives =================
s = new_slide("Project Objectives", "State the main goal, then walk through the five objectives. Link them to outcomes. The ML result is a supporting objective - Power BI is the main focus.")
tb(s, 0.7, 1.5, 12, 0.9, "Main goal: turn two raw used-car listing files into a clean, interactive Power BI dashboard that supports price benchmarking and market decisions.",
   size=20, bold=True, color=NAVY)
tb(s, 0.7, 2.65, 6, 0.5, "Specific objectives", size=20, bold=True, color=TEAL)
bullets(s, ["Combine CarDekho and Cars24 data into one cleaned, consistent dataset", "Model the data as a star schema in Power BI",
            "Create DAX measures and KPIs for listings, prices and depreciation", "Build a 5-page interactive dashboard with slicers",
            "Support it with an ML price model compared across algorithms"], 0.7, 3.2, 7.2, 3.6, size=17)
tb(s, 8.3, 2.65, 4.5, 0.5, "Expected business outcomes", size=20, bold=True, color=TEAL)
bullets(s, ["Faster price benchmarking", "Clear view of depreciation by age, fuel and brand", "Evidence for stocking and pricing decisions"], 8.3, 3.2, 4.5, 3.4, size=17)

# ================= 5. Dataset =================
s = new_slide("Dataset Description", "Source: two public Indian listing datasets. CarDekho from Kaggle (Car details v3), Cars24 scraped from cars24.com by the dataset author. "
              "Rows: 8,128 + 8,015 raw, 14,933 after cleaning. Explain the important columns. Mention honestly: Cars24 has no engine/power columns and CarDekho has no location, so some fields exist for one source only. Counts are listings, not sales.")
table(s, [["Source", "File", "Raw rows × cols", "What it contains"],
          ["CarDekho (Kaggle)", "Car details v3.csv", "8,128 × 13", "name, year, price, km, fuel, seller, transmission, owner, mileage, engine, power, seats"],
          ["Cars24 (scraped)", "cars_24_combined.csv", "8,015 × 10", "car name, year, distance, owners, fuel, RTO location, transmission, car type, price"]],
      0.7, 1.55, 12.0, [2.3, 2.6, 1.9, 5.2], size=14, row_h=0.62)
tb(s, 0.7, 3.65, 12, 0.5, f"Analysis table after cleaning: {N:,} rows  (fact_listings: 28 columns in Power BI)", size=19, bold=True, color=NAVY)
table(s, [["Data type", "Important columns"],
          ["Numeric", "price_inr, km_driven, year, vehicle_age, engine_cc, max_power_bhp, mileage_kmpl, seats, owner"],
          ["Text / category", "brand, model, fuel_type, transmission, body_type, seller_type, location, source, price_segment"],
          ["Flags", "is_price_outlier, is_km_outlier, is_premium_brand"]],
      0.7, 4.2, 12.0, [2.3, 9.7], size=14, row_h=0.5)
tb(s, 0.7, 6.3, 12, 0.6, "Prices are in rupees (INR); vehicle_age = 2026 − manufacturing year. Cars24 location is an RTO code, mapped to the state.", size=14, color=GREY)

# ================= 6. Power Query =================
s = new_slide("Data Cleaning – Power Query", "Be accurate here: the heavy cleaning (schema mapping, duplicate removal, validity rules) was done in the Python pipeline so it is reproducible and "
              "tested. In Power Query you imported the exported CSVs, set data types and checked column quality. Show your Power Query Applied Steps screenshot and "
              "the Column profile (missing %). Duplicates: 1,202 exact duplicate rows were removed from the CarDekho file; no duplicates remain (listing_id unique). Missing values are not filled - engine/power are blank for Cars24 rows.")
bullets(s, ["Import: Get Data → Text/CSV → data/powerbi/ (12 tables)",
            f"Raw rows {RAW_ROWS:,} → {clean['rows_out']:,} clean rows",
            f"Duplicates: {clean['duplicates_removed']:,} exact duplicates removed",
            f"Invalid rows dropped: {clean['dropped_missing_essential'] + clean['dropped_invalid_year'] + clean['dropped_invalid_km']} (missing essentials, impossible year/km)",
            "Missing values: kept as blanks (not invented); imputed only inside the ML model",
            "Transformations: price to rupees, brand/model split, state from RTO code, vehicle_age, price & age buckets",
            "Power Query steps: promote headers → set data types → check column quality/profile"], 0.7, 1.5, 6.3, 5.4, size=16, gap=7)
placeholder(s, 7.3, 1.6, 5.4, 2.4, "[Screenshot: Power Query Editor – Applied Steps]")
placeholder(s, 7.3, 4.2, 5.4, 2.4, "[Screenshot: Column quality / profile (missing %)]")

# ================= 7. Data model =================
s = new_slide("Data Modelling – Star Schema", "Explain the star schema: one fact table (every row is a listing) and small dimension tables for brand, fuel, source, year and location. "
              "Relationships are one-to-many from dimension to fact, single direction. Why star schema: simple, fast slicing and simple DAX. Show your Model view screenshot.")
fact = (3.1, 3.55, 2.9, 1.1)
dims = {"dim_year": (3.15, 1.6, "year (PK)"), "dim_brand": (0.6, 3.6, "brand_id (PK)"), "dim_fuel": (6.3, 3.6, "fuel_id (PK)"),
        "dim_source": (1.2, 5.55, "source_id (PK)"), "dim_location": (5.2, 5.55, "location_id (PK)")}
fc = (fact[0] + fact[2] / 2, fact[1] + fact[3] / 2)
for name, (x, y, key) in dims.items():
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x + 1.15), Inches(y + 0.4), Inches(fc[0]), Inches(fc[1]))
    c.line.color.rgb = GREY; c.line.width = Pt(2)
fb = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *[Inches(v) for v in fact]); fb.fill.solid(); fb.fill.fore_color.rgb = NAVY; fb.line.fill.background()
tf = fb.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
for i, (t, sz, b) in enumerate([("fact_listings", 18, True), (f"{N:,} rows", 13, False)]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = t; r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(sz), b, WHITE, "Calibri"
for name, (x, y, key) in dims.items():
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(2.3), Inches(0.8)); b.fill.solid(); b.fill.fore_color.rgb = TEAL; b.line.fill.background()
    tf = b.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, (t, sz, bold) in enumerate([(name, 15, True), (key, 12, False)]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = t; r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(sz), bold, WHITE, "Calibri"
tb(s, 8.9, 1.5, 3.9, 0.5, "Keys and relationships", size=20, bold=True, color=TEAL)
bullets(s, ["Primary keys: brand_id, fuel_id, source_id, location_id, year, listing_id", "Foreign keys in fact_listings: brand_id, fuel_id, source_id, location_id, year",
            "One-to-many, single direction (dimension → fact)", "predictions_test links to dim_brand on brand",
            "model_metrics and feature_importance are stand-alone tables"], 8.9, 2.05, 3.95, 3.7, size=15, gap=6)
placeholder(s, 8.9, 5.55, 3.95, 1.2, "[Screenshot: Model view]")

# ================= 8. DAX =================
s = new_slide("DAX Calculations", "Do not read the formulas - explain them. Total Listings counts rows in the current filter. Median is used because prices are skewed and 495 listings were flagged as price outliers. "
              "Listing Share uses CALCULATE with ALLSELECTED to remove the brand filter for the denominator but respect slicers. Automatic Share uses CALCULATE to apply a filter inside a measure. "
              "Retention compares median price of 9-11 year old cars to 3-5 year old cars (descriptive only). Test each measure in Power BI Desktop - they are written but untested.")
table(s, [["Measure", "DAX (simplified)", "What it does and why"],
          ["Total Listings", "COUNTROWS(fact_listings)", "KPI card: counts listings in the current filter (each row = one listing)"],
          ["Median Listing Price (Lakh)", "DIVIDE(MEDIAN(price_inr), 100000)", "Typical price in lakh; median resists outliers better than average"],
          ["Listing Share %", "DIVIDE([Total Listings], CALCULATE([Total Listings], ALLSELECTED(fact_listings)))", "CALCULATE changes the filter context to get the denominator, so each brand shows its share of what the slicers select"],
          ["Automatic Share %", "DIVIDE(CALCULATE([Total Listings], transmission = \"Automatic\"), [Total Listings])", "Applies a filter inside the measure to show the automatic-transmission KPI"],
          ["Price Retention 9–11 vs 3–5 Yrs %", "DIVIDE([Median Price 9-11 Yrs], [Median Price 3-5 Yrs])", "Depreciation indicator: how much of the price older cars keep (descriptive)"]],
      0.7, 1.5, 12.0, [2.7, 4.6, 4.7], size=13, row_h=0.84)
tb(s, 0.7, 6.65, 12, 0.35, "Also: SUM/AVERAGE/MEDIAN/DISTINCTCOUNT, RANKX for brand rank, model-performance measures on model_metrics.", size=13, color=GREY)

# ================= 9. Dashboard design =================
s = new_slide("Dashboard Design and Visualisations", "Walk through the five pages and justify each visual: cards for headline numbers, bar charts to compare categories, line charts for trends over age/year, "
              "scatter for relationships, matrix for two-way comparison, slicers so the user chooses source/fuel/brand. Mention tooltips/drill-through only if you actually add them.")
table(s, [["Page", "Visuals used", "Why this visual"],
          ["1  Market Overview", "KPI cards (listings, average, median price), donut (brand, fuel), column chart by year", "Cards give headline numbers; donuts show shares; columns show change over years"],
          ["2  Brand & Model", "Bar charts (listings, average price), top-N model table, price-segment columns, matrix", "Bars rank categories; matrix compares brand × segment"],
          ["3  Depreciation", "Line (age vs median price), scatter (km vs price), fuel lines, retention bars", "Lines show decline; scatter shows relationship and spread"],
          ["4  ML Performance", "Metrics table, column chart (MAE/RMSE), actual-vs-predicted scatter, importance bars", "Compare models and show how close predictions are to actual prices"],
          ["5  Market Intelligence", "Segment & location charts, price histogram, source comparison matrix", "Shows where the market is and how sources differ"]],
      0.7, 1.5, 12.0, [2.3, 5.2, 4.5], size=13, row_h=0.78)
tb(s, 0.7, 6.3, 12, 0.7, "Interactivity: slicers for source, fuel type and brand (synced across pages); cross-filtering between visuals.", size=16, color=NAVY, bold=True)

# ================= 10a / 10b screenshots =================
s = new_slide("Dashboard Output Screenshots (1/2)", "Show the real Power BI pages. Demonstrate a slicer live: select a fuel type or source and show every visual change. Explain what each page answers.")
placeholder(s, 0.7, 1.5, 7.4, 5.3, "[Screenshot: Page 1 – Automobile Market Overview (full dashboard view)]")
placeholder(s, 8.4, 1.5, 4.3, 2.55, "[Screenshot: Page 2 – Brand & Model Analysis]")
placeholder(s, 8.4, 4.25, 4.3, 2.55, "[Screenshot: a slicer applied (e.g. Source = Cars24)]")
s = new_slide("Dashboard Output Screenshots (2/2)", "Pages 3-5. Point out the depreciation curve, the model comparison table and the actual-vs-predicted scatter. Say that ML numbers are on a held-out test set.")
for i, lab in enumerate(["Page 3 – Vehicle Depreciation", "Page 4 – Machine Learning Performance", "Page 5 – Market Intelligence"]):
    placeholder(s, 0.7 + i * 4.1, 1.7, 3.9, 4.6, f"[Screenshot: {lab}]")

# ================= 11. Insights =================
a4, a12, a15 = age_med.get(4.0), age_med.get(12.0), age_med.get(15.0)
dep_pet = None
s = new_slide("Data Analysis and Insights", "Explain each insight with its evidence and the decision it supports. Always say these are associations in listing data, not causes, and that listing counts are not sales or demand. "
              "Automatic cars cost more partly because they are newer and in higher segments; owner count is linked to age.")
rows = [["Insight", "Evidence", "Business decision"],
        ["1  Market is concentrated", f"Maruti {share['Maruti']:.1f}% + Hyundai {share['Hyundai']:.1f}% = {share['Maruti'] + share['Hyundai']:.1f}% of listings", "Dealers: focus sourcing here; buyers get widest choice and most price comparables"],
        ["2  Prices fall steadily with age", f"Median {L(a4)} at 4 yrs → {L(a12)} at 12 yrs → {L(a15)} at 15 yrs (≈11–12% per year)", "Sellers: sell earlier to keep value; buyers: older cars are far cheaper"],
        ["3  Automatics carry a premium", f"Median {L(trans.loc['Automatic','median'])} vs {L(trans.loc['Manual','median'])} manual; only {trans.loc['Automatic','size'] / N * 100:.1f}% of listings", "Price automatics separately; association, not only the gearbox"],
        ["4  Fewer owners, higher price", f"1 owner {L(owner.loc[1.0,'median'])}, 2 owners {L(owner.loc[2.0,'median'])}, 3 owners {L(owner.loc[3.0,'median'])}", "Highlight single-owner history when selling"],
        ["5  SUVs and low-budget cars", f"SUV median {L(body.loc['SUV','median'])} vs hatchback {L(body.loc['Hatchback','median'])} (Cars24); 3–6L segment = {seg['Economy (3-6L)']:.0f}% of listings", "Stock mix: many economy cars, a premium-priced SUV line"]]
table(s, rows, 0.7, 1.5, 12.0, [2.9, 5.0, 4.1], size=13, row_h=0.85)
tb(s, 0.7, 6.65, 12, 0.35, "Counts are listing frequencies, not sales or demand. Relationships are associations, not causal effects.", size=13, color=GREY)

# ================= 11b. Supporting charts =================
s = new_slide("Insights – Supporting Charts", "These native charts are drawn from the same data as the dashboard. Left: brand share of listings. Middle: how the median price drops with vehicle age. "
              "Right: median price by number of previous owners. Recreate similar visuals in Power BI for your dashboard screenshots.")
top = share.head(8)
cd = CategoryChartData(); cd.categories = list(top.index); cd.add_series("Share of listings (%)", [round(v, 1) for v in top.values])
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.5), Inches(4.2), Inches(5.3), cd).chart
style_chart(ch, "Top brands – share of listings (%)", [TEAL]); ch.category_axis.reverse_order = True; ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False
ages = [a for a in range(4, 16) if a in age_med.index]
cd = CategoryChartData(); cd.categories = [str(a) for a in ages]; cd.add_series("Median price (lakh)", [round(age_med[a] / 1e5, 2) for a in ages])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(4.9), Inches(1.5), Inches(4.2), Inches(5.3), cd).chart
style_chart(ch, "Median price (₹ lakh) by vehicle age (yrs)", [NAVY], size=11, fmt='0.0'); ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False
cd = CategoryChartData(); cd.categories = ["1 owner", "2 owners", "3 owners", "4+ owners"]; cd.add_series("Median price (lakh)", [round(owner.loc[o, "median"] / 1e5, 2) for o in (1.0, 2.0, 3.0, 4.0)])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(9.2), Inches(1.5), Inches(3.7), Inches(5.3), cd).chart
style_chart(ch, "Median price (₹ lakh) by owners", [AMBER], size=11, fmt='0.0'); ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False

# ================= 12. Conclusion =================
s = new_slide("Conclusion and Future Scope", "Summarise achievements and be honest. ML result: Random Forest was selected by cross-validation; test MAE about 79 thousand rupees, R2 about 0.82, MAPE about 15%. "
              "Update these numbers if you re-run the pipeline with XGBoost. Future scope: listing dates for real trends, condition data, more sources, Power BI Service publishing.")
tb(s, 0.7, 1.5, 6, 0.5, "What was achieved", size=20, bold=True, color=TEAL)
bullets(s, [f"Integrated and cleaned {N:,} listings from two sources", "Star-schema model with DAX measures and KPIs", "5-page interactive dashboard with slicers",
            f"ML price model: {best['model']}, test MAE ₹{best['test_mae']:,.0f}, R² {best['test_r2']:.2f}, MAPE {best['test_mape_pct']:.0f}%",
            "How it solves the problem: one view to benchmark asking prices, depreciation and brand mix"], 0.7, 2.05, 6.3, 4.6, size=16)
tb(s, 7.4, 1.5, 5.3, 0.5, "Future scope", size=20, bold=True, color=TEAL)
bullets(s, ["Add listing dates for true market trends", "Add condition, accident and service data", "More cities and platforms; live data refresh",
            "Publish to Power BI Service for sharing", "Add price prediction intervals"], 7.4, 2.05, 5.3, 4.0, size=16)
tb(s, 0.7, 6.55, 12, 0.4, "ML figures are from a 3-model run (Random Forest, Linear Regression, Decision Tree); update after the final run with XGBoost.", size=12, color=GREY)

# ================= 13. Thank you =================
s = prs.slides.add_slide(BLANK); state["n"] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb(s, 0.8, 2.3, 11.7, 1.4, "Thank You", size=60, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(5.9), Inches(3.9), Inches(1.5), Inches(0.08)); acc.fill.solid(); acc.fill.fore_color.rgb = AMBER; acc.line.fill.background()
tb(s, 0.8, 4.2, 11.7, 0.8, "Questions & Answers", size=30, color=RGBColor(0xDC, 0xE6, 0xF2), align=PP_ALIGN.CENTER)
tb(s, 0.8, 5.3, 11.7, 0.6, "   |   ".join(n for n, _ in TEAM), size=18, color=AMBER, align=PP_ALIGN.CENTER)
s.notes_slide.notes_text_frame.text = ("Be ready for: why a star schema? why median not average? how were duplicates handled? what does Listing Share % do? "
                                      "why are automatics pricier (association vs cause)? what are the limitations (listing prices, no condition data, two sources differ)?")

out = ROOT / "docs" / "PowerBI_Project_Presentation.pptx"
prs.save(out); print("Saved", out, "slides:", len(prs.slides))
