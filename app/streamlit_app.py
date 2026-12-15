"""AutoInsight AI - Streamlit interface.  Run:  streamlit run app/streamlit_app.py

NOTE: this file was written and syntax-checked but NOT executed in the build environment
(Streamlit could not be installed there). Test it locally after running the pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from autoinsight.config import get_path, load_config
from autoinsight.eda import market as mk
from autoinsight.explain import shap_explain as sx
from autoinsight.models.predict import ModelNotTrainedError, PricePredictor, find_comparables

st.set_page_config(page_title="AutoInsight AI", page_icon="🚗", layout="wide")
st.markdown("""
<style>
.main-title {background:linear-gradient(90deg,#0b2545,#13315c 60%,#8da9c4);color:white;padding:18px 24px;
             border-radius:12px;margin-bottom:12px}
.main-title h1 {margin:0;font-size:2rem}.main-title p {margin:4px 0 0 0;opacity:.85}
.price-card {background:#eef4ff;border-left:6px solid #13315c;padding:16px;border-radius:8px;font-size:1.6rem;font-weight:700}
</style>
<div class="main-title"><h1>🚗 AutoInsight AI</h1>
<p>Used-car market analytics &amp; listing-price prediction</p></div>""", unsafe_allow_html=True)

cfg = load_config()
LIMITS = ("Estimates are model predictions of LISTING (asking) prices learned from the loaded listing "
          "datasets - not transaction prices, valuations or offers. Condition, accidents, service history and "
          "negotiation are not captured. Explanations show associations learned by the model, not causal effects. "
          "Listing counts are not sales or demand.")


@st.cache_data
def load_data():
    p = get_path(cfg, "processed_dir") / "listings_features.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource
def load_predictor():
    return PricePredictor(cfg)


df = load_data()
if df is None:
    st.error("No processed data found. Add the dataset(s) under data/raw/ and run: python scripts/run_pipeline.py")
    st.stop()

page = st.sidebar.radio("Navigate", ["Market Overview", "Brand Analysis", "Depreciation Analysis",
                                     "Model Performance", "Price Prediction"])
srcs = sorted(df["source"].unique())
st.sidebar.caption("Data sources loaded: " + ", ".join(srcs))
if len(srcs) < 2:
    st.sidebar.warning("Only one source is loaded - results do not represent two integrated datasets.")
sel = st.sidebar.multiselect("Filter by source", srcs, default=srcs)
df = df[df["source"].isin(sel)]


if page == "Market Overview":
    ov = mk.market_overview(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total listings", f"{ov['total_listings']:,}")
    c2.metric("Average listing price", f"₹{ov['avg_price_inr']/1e5:,.2f} L")
    c3.metric("Median listing price", f"₹{ov['median_price_inr']/1e5:,.2f} L")
    c4.metric("Brands", ov["n_brands"])
    a, b = st.columns(2)
    a.subheader("Fuel type share (of listings)"); a.bar_chart(mk.share_table(df, "fuel_type").set_index("fuel_type")["listings"])
    b.subheader("Transmission share (of listings)"); b.bar_chart(mk.share_table(df, "transmission").set_index("transmission")["listings"])
    st.subheader("Price segments"); st.bar_chart(mk.segment_table(df).set_index("price_segment")["listings"])
    st.subheader("Listings by manufacturing year"); st.line_chart(mk.year_trend(df).set_index("year")["listings"])
    loc = mk.location_summary(df)
    if len(loc):
        st.subheader("Location-wise listings"); st.bar_chart(loc.head(15).set_index("location")["listings"])
    if len(srcs) > 1:
        st.subheader("Dataset-source comparison"); st.dataframe(mk.source_comparison(df))
    st.caption("Counts are listing frequencies, not sales or consumer demand.")

elif page == "Brand Analysis":
    bs = mk.brand_summary(df)
    st.subheader("Top brands by listing count"); st.bar_chart(bs.head(15).set_index("brand")["listings"])
    st.subheader("Median listing price by brand (₹)"); st.bar_chart(bs.head(15).set_index("brand")["median_price"])
    st.subheader("Most listed models"); st.dataframe(mk.model_popularity(df, 20))
    st.dataframe(bs)

elif page == "Depreciation Analysis":
    dep = mk.depreciation_by_age(df)
    st.subheader("Vehicle age vs median listing price"); st.line_chart(dep.set_index("vehicle_age")["median_price"])
    a, b = st.columns(2)
    a.subheader("Approx. annual value loss by fuel type (%)")
    a.dataframe(mk.annual_depreciation_by_group(df, "fuel_type"))
    b.subheader("Brand price retention (9-11 yr vs 3-5 yr)")
    b.dataframe(mk.brand_retention(df))
    st.subheader("Model-wise resale (approx. annual value loss %)"); st.dataframe(mk.model_resale(df))
    st.caption("Descriptive statistics from listing data; not a causal estimate of depreciation.")

elif page == "Model Performance":
    res = get_path(cfg, "results_dir")
    comp = res / "model_comparison.csv"
    if not comp.exists():
        st.error("Run the pipeline first."); st.stop()
    st.dataframe(pd.read_csv(comp).drop(columns=["best_params"], errors="ignore"))
    fig_dir = get_path(cfg, "figures_dir")
    for name in ["model_comparison.png", "actual_vs_predicted.png", "residuals.png",
                 "shap_summary_beeswarm.png", "shap_global_importance.png"]:
        if (fig_dir / name).exists():
            st.image(str(fig_dir / name), caption=name)
    fi = res / "feature_importance.csv"
    if fi.exists():
        st.subheader("Feature importance"); st.dataframe(pd.read_csv(fi))

else:
    try:
        predictor = load_predictor()
    except ModelNotTrainedError as exc:
        st.error(str(exc)); st.stop()
    cat = predictor.metadata["catalog"]
    st.subheader("Enter vehicle details")
    c1, c2, c3 = st.columns(3)
    brand = c1.selectbox("Brand", cat["brands"])
    models = cat["models_by_brand"].get(brand, [])
    model = c1.selectbox("Model", [""] + models)
    year = c2.number_input("Manufacturing year", 1995, cfg["reference_year"], cfg["reference_year"] - 5)
    km = c2.number_input("Kilometres driven", 0, 1_000_000, 40_000, step=1000)
    owner = c2.selectbox("Previous owners (1 = first owner)", [1, 2, 3, 4])
    fuel = c3.selectbox("Fuel type", cat["fuel_type"])
    trans = c3.selectbox("Transmission", cat["transmission"])
    seller = c3.selectbox("Seller type", [""] + cat.get("seller_type", []))
    c4, c5, c6, c7 = st.columns(4)
    mileage = c4.number_input("Mileage (kmpl, 0 = unknown)", 0.0, 50.0, 0.0)
    engine = c5.number_input("Engine capacity (cc, 0 = unknown)", 0, 7000, 0)
    power = c6.number_input("Max power (bhp, 0 = unknown)", 0.0, 800.0, 0.0)
    seats = c7.number_input("Seats (0 = unknown)", 0, 10, 0)
    location = st.selectbox("Location", [""] + cat.get("location", [])) if cat.get("location") else ""

    if st.button("Predict listing price", type="primary"):
        raw = {"brand": brand, "model": model or None, "year": year, "km_driven": km, "owner": owner,
               "fuel_type": fuel, "transmission": trans, "seller_type": seller or None, "location": location or None,
               "mileage_kmpl": mileage or None, "engine_cc": engine or None,
               "max_power_bhp": power or None, "seats": seats or None}
        out = predictor.predict(raw)
        if not out["ok"]:
            for e in out["errors"]:
                st.error(e)
        else:
            for w in out["warnings"]:
                st.warning(w)
            st.markdown(f"<div class='price-card'>Estimated listing price: ₹{out['predicted_price_inr']:,.0f} "
                        f"(≈ ₹{out['predicted_price_inr']/1e5:,.2f} lakh)</div>", unsafe_allow_html=True)
            st.caption(f"Model: {out['model_name']}")
            if sx.HAS_SHAP:
                try:
                    bg = df.sample(min(100, len(df)), random_state=0)
                    from autoinsight.features.engineering import add_features, prepare_model_frame
                    m = predictor.metadata
                    Xb = prepare_model_frame(add_features(bg, m["reference_year"], m["premium_brands"]),
                                             m["numeric_features"], m["categorical_features"])
                    ex = sx.ShapExplainer(predictor.model, Xb, m["numeric_features"], m["categorical_features"])
                    contrib = ex.explain_one(out["frame"])
                    st.subheader("Why this estimate? (SHAP)")
                    fig = sx.plot_contributions(contrib); st.pyplot(fig); plt.close(fig)
                    st.dataframe(contrib)
                    st.caption("SHAP shows how the model's output depends on each input. It is not a causal claim.")
                except Exception as exc:
                    st.info(f"SHAP explanation unavailable for this model: {exc}")
            else:
                st.info("Install `shap` to see per-prediction explanations.")
            st.subheader("Comparable listings in the dataset")
            comp = find_comparables(df, out["clean_input"], cfg["reference_year"], k=5)
            st.dataframe(comp) if len(comp) else st.write("No comparable listings found.")
    with st.expander("Model limitations"):
        st.write(LIMITS)
