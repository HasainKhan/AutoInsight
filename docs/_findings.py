"""Data-driven sentences for the report/slides, computed from results/ and data/processed/ (never typed by hand)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from autoinsight.eda import market as mk  # noqa: E402


def compute():
    f = ROOT / "data" / "processed" / "listings_features.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    out = {}
    bs = mk.brand_summary(df)
    out["brands"] = ("The five most frequently listed brands are " + ", ".join(
        f"{r.brand} ({r.listing_share_pct:.1f}% of listings)" for r in bs.head(5).itertuples()) +
        ". These are listing counts, not sales volumes or consumer demand.")
    fu = mk.share_table(df, "fuel_type")
    out["fuel"] = "Fuel-type share of listings: " + ", ".join(f"{r.fuel_type} {r.share_pct:.1f}%" for r in fu.itertuples()) + "."
    tr = mk.share_table(df, "transmission")
    out["trans"] = "Transmission share: " + ", ".join(f"{r.transmission} {r.share_pct:.1f}%" for r in tr.itertuples()) + "."
    if df["source"].nunique() > 1:
        sc = mk.source_comparison(df)
        out["source"] = ("Dataset-source comparison: " + "; ".join(
            f"{r.source} has {r.listings:,} listings, median price INR {r.median_price:,.0f}, mean vehicle age {r.avg_age:.1f} years, "
            f"mean kilometres {r.avg_km:,.0f}" for r in sc.itertuples()) +
            ". The two platforms list different mixes of cars, so price differences between sources reflect both the sample "
            "composition and platform pricing and should not be read as one platform being 'cheaper'.")
    dep = mk.annual_depreciation_by_group(df, "fuel_type")
    if len(dep):
        out["dep_fuel"] = ("Approximate annual decline in listing price with vehicle age (log-linear fit within group, descriptive only): " +
                           ", ".join(f"{r.fuel_type} {r.annual_depreciation_pct:.1f}% per year (n={r.listings:,})" for r in dep.itertuples()) + ".")
    ret = mk.brand_retention(df)
    if len(ret) >= 4:
        hi, lo = ret.head(3), ret.tail(3)
        out["retention"] = ("Among brands with enough listings, the highest ratio of 9-11-year-old to 3-5-year-old median listing price is for " +
                            ", ".join(f"{r.brand} ({r.retention_pct:.0f}%)" for r in hi.itertuples()) + " and the lowest for " +
                            ", ".join(f"{r.brand} ({r.retention_pct:.0f}%)" for r in lo.itertuples()) + ". This depends on the model, source and age mix of each brand's listings (a ratio above 100% means the older listings in the sample are pricier models, not that cars gain value).")
    cols = [c for c in ["vehicle_age", "km_driven", "engine_cc", "max_power_bhp", "mileage_kmpl"] if c in df and df[c].notna().sum() > 50]
    corr = df[["price_inr"] + cols].corr()["price_inr"].drop("price_inr")
    out["corr"] = "Pearson correlation with listing price: " + ", ".join(f"{k} {v:+.2f}" for k, v in corr.items()) + \
                  ". Engine and power are only available for one source, so their correlation is computed on those rows."
    seg = mk.segment_table(df)
    out["segments"] = "Price-segment shares: " + ", ".join(f"{r.price_segment} {r.share_pct:.1f}%" for r in seg.itertuples()) + "."
    loc = mk.location_summary(df)
    if len(loc):
        out["location"] = ("Most listings by location (state for RTO codes): " + ", ".join(f"{r.location} ({r.listings:,})" for r in loc.head(5).itertuples()) +
                           ". Location is only available for the source that provides it.")
    # model interpretation
    mj, pj = ROOT / "results" / "metrics.json", ROOT / "results" / "predictions_test.csv"
    if mj.exists() and pj.exists():
        m = json.loads(mj.read_text())
        comp = pd.DataFrame(m["comparison"]).sort_values("cv_rmse_mean")
        best = comp.iloc[0]
        txt = [f"{best['model']} had the lowest cross-validated RMSE (INR {best['cv_rmse_mean']:,.0f} +/- {best['cv_rmse_std']:,.0f}) and was selected."]
        for r in comp.iloc[1:].itertuples():
            gap = r.cv_rmse_mean - best["cv_rmse_mean"]
            note = "within about one standard deviation of the CV estimate, so the models are not clearly separated" if gap <= best["cv_rmse_std"] * 1.5 else "clearly behind in cross-validation"
            txt.append(f"{r.model} CV RMSE was INR {r.cv_rmse_mean:,.0f} ({note}).")
        t = comp.set_index("model")
        lowest_test = t["test_rmse"].idxmin()
        if lowest_test != best["model"]:
            txt.append(f"On the held-out test set {lowest_test} had the lowest RMSE (INR {t.loc[lowest_test,'test_rmse']:,.0f}), differing from the "
                       f"CV-based choice; this indicates the top models perform similarly and that RMSE is sensitive to a small number of expensive cars.")
        out["model_cmp"] = " ".join(txt)
        p = pd.read_csv(pj).merge(df[["listing_id", "source", "price_segment"]], on="listing_id", how="left")
        by = lambda g: p.groupby(g).agg(n=("listing_id", "size"), mae=("residual", lambda s: s.abs().mean()), mape=("abs_pct_error", "mean"))
        s1, s2 = by("source"), by("price_segment")
        out["err_source"] = "Selected-model test error by source: " + "; ".join(f"{k} MAE INR {r.mae:,.0f}, MAPE {r.mape:.1f}% (n={int(r.n)})" for k, r in s1.iterrows()) + "."
        out["err_segment"] = "Selected-model test error by price segment: " + "; ".join(f"{k} MAE INR {r.mae:,.0f}, MAPE {r.mape:.1f}% (n={int(r.n)})" for k, r in s2.iterrows()) + \
                             ". Segments with few test listings (e.g. the premium segment) give unstable estimates."
    fi = ROOT / "results" / "feature_importance.csv"
    if fi.exists():
        imp = pd.read_csv(fi)
        method = imp["method"].iloc[0]
        top = imp[imp["method"] == method].head(6)
        out["importance"] = f"Most important features by {method}: " + ", ".join(top["feature"]) + "."
    return out
