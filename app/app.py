"""Credit Default Decision Support - Streamlit app (Task 5).

Run from the project root:   streamlit run app/app.py

The app is a DECISION-SUPPORT tool: it estimates the risk of payment difficulties and explains the main
factors. It never approves or rejects a loan by itself.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:            # the saved pipeline imports src.features / src.pipeline
    sys.path.insert(0, str(ROOT))

from src import scoring as sc  # noqa: E402

st.set_page_config(page_title="Credit Default Decision Support", page_icon="🏦", layout="wide")


# ======================================================================================
# Load model artifacts (cached once per server process)
# ======================================================================================
@st.cache_resource(show_spinner="Loading the model...")
def get_artifacts() -> sc.Artifacts:
    return sc.load_artifacts()


try:
    art = get_artifacts()
except Exception as exc:  # show a readable message instead of a stack trace
    st.error(f"The model could not be loaded: **{type(exc).__name__}** - {exc}")
    st.markdown(
        "Checklist: (1) `models/credit_pipeline.joblib`, `calibrator.joblib`, `feature_schema.json` and "
        "`threshold.json` exist; (2) the `src/` folder (including `utils.py`) is next to `app/`; "
        "(3) `requirements.txt` pins the same library versions that trained the model."
    )
    st.stop()

SCHEMA = art.schema
RAW_COLS = set(SCHEMA["raw_feature_names"])
CFG = art.threshold_cfg


def has(col: str) -> bool:
    return col in RAW_COLS


def categories(col: str, fallback: list[str]) -> list[str]:
    meta = SCHEMA["columns"].get(col)
    return list(meta["allowed_values"]) if meta and meta["kind"] == "categorical" else fallback


def mode_of(col: str, fallback: str) -> str:
    meta = SCHEMA["columns"].get(col)
    return meta["mode"] if meta and meta.get("mode") else fallback


# ======================================================================================
# Sidebar: decision threshold + safety notes
# ======================================================================================
st.sidebar.title("Decision settings")
lo, hi = CFG.get("slider_range_suggestion", [0.05, 0.50])
DEFAULT_THR = float(min(max(art.default_threshold, lo), hi))
st.session_state.setdefault("thr", DEFAULT_THR)
thr = st.sidebar.slider(
    "Review threshold (estimated probability)", float(lo), float(hi), step=0.005, format="%.3f", key="thr",
    help="Applicants whose estimated probability is at or above this line are flagged for manual review.",
)
st.sidebar.button("Reset to recommended", on_click=lambda: st.session_state.update(thr=DEFAULT_THR))
ratio = sc.cost_ratio_for_threshold(thr)
st.sidebar.caption(
    f"Recommended: **{DEFAULT_THR:.3f}**. At {thr:.3f} the tool behaves as if missing a defaulter costs about "
    f"**{ratio:.1f}x** more than a false alarm. Lower threshold = more applicants flagged, fewer defaulters missed."
)
tm = CFG.get("test_metrics_at_threshold", {})
if tm and abs(thr - DEFAULT_THR) < 1e-9:
    st.sidebar.caption(
        f"On the held-out test set at the recommended threshold: recall {tm.get('recall', float('nan')):.0%}, "
        f"precision {tm.get('precision', float('nan')):.0%}, {tm.get('flag_rate', float('nan')):.0%} of applicants flagged."
    )
st.sidebar.divider()
st.sidebar.info(
    "**Decision support only.** The score is an estimate from historical data. A trained person must make the "
    "final decision, and it must never rest on gender, age or family status alone."
)
for w in art.load_warnings:
    st.sidebar.warning(w)


# ======================================================================================
# Helpers for the single-applicant form
# ======================================================================================
EMP_EMPLOYED, EMP_NONE = "Employed (enter years below)", "Pensioner / no employment record"
NOT_SPECIFIED = "Not specified"

OPTIONS = {
    "w_contract": categories("NAME_CONTRACT_TYPE", ["Cash loans", "Revolving loans"]),
    "w_income_type": categories("NAME_INCOME_TYPE", ["Working"]),
    "w_education": categories("NAME_EDUCATION_TYPE", ["Secondary / secondary special"]),
    "w_family": categories("NAME_FAMILY_STATUS", ["Married"]),
    "w_gender": categories("CODE_GENDER", ["F", "M"]),
    "w_own_car": ["N", "Y"],
    "w_own_realty": ["Y", "N"],
    "w_occupation": [NOT_SPECIFIED] + categories("OCCUPATION_TYPE", []),
    "w_org": [NOT_SPECIFIED] + categories("ORGANIZATION_TYPE", []),
    "w_emp_status": [EMP_EMPLOYED, EMP_NONE],
    "w_region": [1, 2, 3],
}

DEFAULTS = {
    "w_contract": mode_of("NAME_CONTRACT_TYPE", OPTIONS["w_contract"][0]),
    "w_credit": 500_000, "w_annuity": 25_000, "w_goods": 450_000, "w_income": 150_000,
    "w_age": 40, "w_emp_status": EMP_EMPLOYED, "w_emp_years": 5.0,
    "w_income_type": mode_of("NAME_INCOME_TYPE", OPTIONS["w_income_type"][0]),
    "w_education": mode_of("NAME_EDUCATION_TYPE", OPTIONS["w_education"][0]),
    "w_family": mode_of("NAME_FAMILY_STATUS", OPTIONS["w_family"][0]),
    "w_children": 0, "w_own_car": "N", "w_own_realty": "Y",
    "w_gender": mode_of("CODE_GENDER", OPTIONS["w_gender"][0]),
    "w_ext1_on": False, "w_ext1": 0.50, "w_ext2_on": True, "w_ext2": 0.57, "w_ext3_on": True, "w_ext3": 0.54,
    "w_region": 2, "w_id_years": 8.0, "w_occupation": NOT_SPECIFIED, "w_org": NOT_SPECIFIED,
    "w_car_age": 5, "w_enq_year": 1,
}
for key, val in DEFAULTS.items():
    st.session_state.setdefault(key, val)

PRESETS = {
    "Typical applicant": dict(DEFAULTS),
    "Lower-risk example": {
        "w_age": 48, "w_income": 240_000, "w_credit": 400_000, "w_annuity": 20_000, "w_goods": 360_000,
        "w_education": "Higher education", "w_emp_years": 12.0, "w_family": "Married", "w_own_car": "Y",
        "w_ext1_on": True, "w_ext1": 0.72, "w_ext2": 0.75, "w_ext3": 0.70, "w_region": 1, "w_id_years": 12.0,
    },
    "Higher-risk example": {
        "w_age": 26, "w_income": 110_000, "w_credit": 900_000, "w_annuity": 40_000, "w_goods": 800_000,
        "w_education": "Lower secondary", "w_emp_years": 0.8, "w_family": "Single / not married",
        "w_ext1_on": False, "w_ext2": 0.30, "w_ext3": 0.28, "w_region": 3, "w_id_years": 2.0, "w_enq_year": 4,
    },
}


def apply_preset(name: str) -> None:
    for key, val in PRESETS[name].items():
        if key in OPTIONS and val not in OPTIONS[key]:
            continue                                   # option not available in this model's schema
        st.session_state[key] = val


def build_record(s) -> dict:
    """Translate the friendly form values into the raw columns the model was trained on."""
    rec = {
        "NAME_CONTRACT_TYPE": s["w_contract"],
        "AMT_CREDIT": float(s["w_credit"]), "AMT_ANNUITY": float(s["w_annuity"]),
        "AMT_GOODS_PRICE": float(s["w_goods"]) if s["w_goods"] > 0 else None, "AMT_INCOME_TOTAL": float(s["w_income"]),
        "DAYS_BIRTH": -int(round(s["w_age"] * sc.DAYS_PER_YEAR)),
        "NAME_INCOME_TYPE": s["w_income_type"], "NAME_EDUCATION_TYPE": s["w_education"],
        "NAME_FAMILY_STATUS": s["w_family"], "CNT_CHILDREN": int(s["w_children"]),
        "CNT_FAM_MEMBERS": 1 + int(s["w_children"]) + (1 if s["w_family"] in ("Married", "Civil marriage") else 0),
        "FLAG_OWN_CAR": s["w_own_car"], "FLAG_OWN_REALTY": s["w_own_realty"],
        "OWN_CAR_AGE": float(s["w_car_age"]) if s["w_own_car"] == "Y" else None,
        "EXT_SOURCE_1": float(s["w_ext1"]) if s["w_ext1_on"] else None,
        "EXT_SOURCE_2": float(s["w_ext2"]) if s["w_ext2_on"] else None,
        "EXT_SOURCE_3": float(s["w_ext3"]) if s["w_ext3_on"] else None,
        "REGION_RATING_CLIENT": int(s["w_region"]), "REGION_RATING_CLIENT_W_CITY": int(s["w_region"]),
        "DAYS_ID_PUBLISH": -int(round(s["w_id_years"] * sc.DAYS_PER_YEAR)),
        "AMT_REQ_CREDIT_BUREAU_YEAR": float(s["w_enq_year"]),
        "OCCUPATION_TYPE": None if s["w_occupation"] == NOT_SPECIFIED else s["w_occupation"],
    }
    if s["w_emp_status"] == EMP_NONE:                  # same encoding as Task 1 (placeholder -> NaN + flag)
        rec.update(DAYS_EMPLOYED=None, DAYS_EMPLOYED_ANOM=1, ORGANIZATION_TYPE=None)
    else:
        rec.update(DAYS_EMPLOYED=-float(s["w_emp_years"]) * sc.DAYS_PER_YEAR, DAYS_EMPLOYED_ANOM=0,
                   ORGANIZATION_TYPE=None if s["w_org"] == NOT_SPECIFIED else s["w_org"])
    if has("CODE_GENDER"):
        rec["CODE_GENDER"] = s["w_gender"]
    return rec


def reasons_chart(reasons: list[dict]):
    items = reasons[::-1]
    vals = [r["shap"] for r in items]
    labels = [f"{r['label']} = {r['value']}" + ("  (sensitive)" if r["sensitive"] else "") for r in items]
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(items) + 1.1))
    ax.barh(labels, vals, color=["#d62728" if v > 0 else "#2e8b57" for v in vals])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Effect on the risk score  (right = raises risk, left = lowers risk)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def waterfall_figure(Z: pd.DataFrame, raw_view: pd.DataFrame, sv: np.ndarray, base: float):
    import shap

    data = []
    for name, raw, cat in art.fmap:
        data.append(raw_view.iloc[0][raw] if cat is None else Z.iloc[0][name])
    expl = shap.Explanation(values=sv[0], base_values=base, data=np.array(data, dtype=object),
                            feature_names=Z.columns.tolist())
    plt.figure()
    shap.plots.waterfall(expl, max_display=12, show=False)
    return plt.gcf()


def render_single(record: dict, threshold: float) -> None:
    X = sc.frame_from_record(record, SCHEMA)
    errors, warns = sc.validate_frame(X, SCHEMA)
    if errors[0]:
        st.error("Please fix the following before scoring:\n\n" + "\n".join(f"- {e}" for e in errors[0]))
        return
    for w in warns[0]:
        st.warning(w)

    _, prob = sc.score_frame(art, X)
    p = float(prob[0])
    Z, raw_view, sv, base = sc.explain_frame(art, X)
    reasons = sc.reasons_for_row(art, sv[0], raw_view.iloc[0], k=8)
    flagged, band = p >= threshold, sc.risk_band(p, threshold)

    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated probability of payment difficulties", sc.fmt_prob(p),
              delta=f"{(max(p, sc.PROB_FLOOR) - art.base_rate) * 100:+.1f} pts vs portfolio average ({art.base_rate:.1%})",
              delta_color="inverse")
    c2.metric("Risk band", band)
    c3.metric("Decision support", "Flag for manual review" if flagged else "No flag")
    st.progress(min(max(p, 0.0) / (2 * threshold), 1.0),
                text=f"Estimated probability {sc.fmt_prob(p)}  |  review line at {threshold:.1%} (right edge = 2x the line)")
    if flagged:
        st.warning("This application is **above the review threshold**. A loan officer should look at it more closely "
                   "(documents, affordability, history). This is not an automatic rejection.")
    else:
        st.success("This application is **below the review threshold**. Normal processing is suggested; "
                   "the estimate does not replace the usual checks.")

    st.subheader("Why? Main factors behind this estimate")
    st.write(sc.reasons_sentence(reasons, n=4))
    fig = reasons_chart(reasons)
    st.pyplot(fig)
    plt.close(fig)
    if any(r["sensitive"] for r in reasons):
        st.info("Factors marked **(sensitive)** (gender, age, family status) influence this model. They are shown for "
                "transparency; a decision must not be based on them. See the *About the model* tab.")
    st.caption("Bars show each factor's effect on the model's raw score (SHAP). They explain the model, not cause and effect.")

    with st.expander("Technical detail: full SHAP waterfall"):
        try:
            fig_w = waterfall_figure(Z, raw_view, sv, base)
            st.pyplot(fig_w)
            plt.close(fig_w)
        except Exception as exc:
            st.caption(f"Waterfall unavailable ({type(exc).__name__}).")

    summary = {k: v for k, v in record.items()}
    summary.update(estimated_probability=round(p, 4), review_threshold=round(threshold, 4), risk_band=band,
                   flagged_for_review=bool(flagged), main_factors=sc.reasons_sentence(reasons, n=4),
                   scored_at=datetime.now().isoformat(timespec="seconds"))
    st.download_button("Download this assessment (CSV)", pd.DataFrame([summary]).to_csv(index=False),
                       file_name="assessment.csv", mime="text/csv")


# ======================================================================================
# Page
# ======================================================================================
st.title("🏦 Credit Default Decision Support")
st.caption("Estimates the risk that a loan applicant will have payment difficulties and explains the main factors. "
           "Built on the Home Credit Default Risk data. **Decision support only - not an automated lending decision.**")

tab_single, tab_batch, tab_about = st.tabs(["Single applicant", "Batch scoring (CSV)", "About the model"])

# ----------------------------------------------------------------------- single applicant
with tab_single:
    st.markdown("Quick start:")
    pc = st.columns(len(PRESETS))
    for col, name in zip(pc, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), key=f"preset_{name}")

    with st.form("applicant_form"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Loan**")
            st.selectbox("Loan type", OPTIONS["w_contract"], key="w_contract")
            st.number_input("Loan amount", min_value=1_000, max_value=10_000_000, step=10_000, key="w_credit")
            st.number_input("Yearly repayment (annuity)", min_value=100, max_value=1_000_000, step=1_000, key="w_annuity")
            st.number_input("Price of the goods financed", min_value=0, max_value=10_000_000, step=10_000, key="w_goods",
                            help="Use 0 if unknown; it will be treated as not provided.")
        with b:
            st.markdown("**Applicant**")
            st.number_input("Yearly income", min_value=1_000, max_value=500_000_000, step=5_000, key="w_income")
            st.slider("Age (years)", 18, 75, key="w_age")
            st.radio("Employment", OPTIONS["w_emp_status"], key="w_emp_status")
            st.number_input("Years in current job", min_value=0.0, max_value=50.0, step=0.5, key="w_emp_years",
                            help="Ignored when 'Pensioner / no employment record' is selected.")
            st.selectbox("Income type", OPTIONS["w_income_type"], key="w_income_type")
            st.selectbox("Education", OPTIONS["w_education"], key="w_education")
        with c:
            st.markdown("**Household and assets**")
            st.selectbox("Family status", OPTIONS["w_family"], key="w_family")
            st.number_input("Number of children", min_value=0, max_value=15, step=1, key="w_children")
            st.selectbox("Owns a car", OPTIONS["w_own_car"], key="w_own_car")
            st.selectbox("Owns real estate", OPTIONS["w_own_realty"], key="w_own_realty")
            if has("CODE_GENDER"):
                st.selectbox("Gender (sensitive - used by the current model)", OPTIONS["w_gender"], key="w_gender")

        st.markdown("**External credit scores** (0 = worst, 1 = best; these are the strongest predictors - tick only those you have)")
        e1, e2, e3 = st.columns(3)
        for col, n in zip((e1, e2, e3), (1, 2, 3)):
            with col:
                st.checkbox(f"External score {n} available", key=f"w_ext{n}_on")
                st.slider(f"External score {n}", 0.0, 1.0, step=0.01, key=f"w_ext{n}")

        with st.expander("More details (optional)"):
            m1, m2, m3 = st.columns(3)
            m1.selectbox("Region rating (1 = best, 3 = worst)", OPTIONS["w_region"], key="w_region")
            m1.number_input("Years since ID document was issued", min_value=0.0, max_value=60.0, step=0.5, key="w_id_years")
            m2.selectbox("Occupation", OPTIONS["w_occupation"], key="w_occupation")
            m2.selectbox("Employer type", OPTIONS["w_org"], key="w_org")
            m3.number_input("Age of the car (years, if owned)", min_value=0, max_value=60, step=1, key="w_car_age")
            m3.number_input("Credit-bureau enquiries in the last year", min_value=0, max_value=50, step=1, key="w_enq_year")
        st.caption("Anything not asked here is filled with the typical value from the training data.")
        submitted = st.form_submit_button("Assess applicant", type="primary")

    if submitted:
        st.session_state["last_record"] = build_record(st.session_state)
    if "last_record" in st.session_state:        # re-render so the sidebar slider updates the result live
        render_single(st.session_state["last_record"], thr)
    else:
        st.info("Fill in the form (or pick a quick-start example) and press **Assess applicant**.")

# ----------------------------------------------------------------------- batch scoring
def render_batch() -> None:
    st.markdown(
        "Upload a CSV with **the same column names as the original dataset** (for example `AMT_CREDIT`, `AMT_INCOME_TOTAL`, "
        "`DAYS_BIRTH`). `DAYS_*` columns are **negative days before the application**. Missing columns are filled with typical "
        f"values. Maximum {sc.MAX_BATCH_ROWS:,} rows."
    )
    st.download_button("Download CSV template", sc.batch_template(SCHEMA).to_csv(index=False),
                       file_name="applicants_template.csv", mime="text/csv")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        if up.size > 15 * 1024 * 1024:
            st.error("File is larger than 15 MB.")
            return
        try:
            df_up = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read the file as CSV: {exc}")
            return
        if df_up.empty:
            st.error("The file has no rows.")
            return
        if len(df_up) > sc.MAX_BATCH_ROWS:
            st.error(f"The file has {len(df_up):,} rows; the limit is {sc.MAX_BATCH_ROWS:,}. Please split it.")
            return
        rep = sc.batch_column_report(df_up, SCHEMA)
        if rep["missing_required"]:
            st.error("Required columns are missing: " + ", ".join(f"`{c}`" for c in rep["missing_required"]))
            return
        if rep["missing_recommended"]:
            st.warning("Recommended columns not found (typical values will be used, which makes estimates less specific): "
                       + ", ".join(f"`{c}`" for c in rep["missing_recommended"]))
        if rep["unknown"]:
            st.info(f"{len(rep['unknown'])} column(s) are not used by the model and were ignored.")

        key = (up.name, up.size, len(df_up))
        if st.session_state.get("batch_key") != key:
            with st.spinner("Scoring..."):
                res, problems = sc.score_batch(art, df_up)
            st.session_state.update(batch_key=key, batch_res=res, batch_problems=problems)
        res, problems = st.session_state["batch_res"], st.session_state["batch_problems"]

        if len(problems):
            st.error(f"{len(problems)} row(s) could not be scored and were skipped:")
            st.dataframe(problems, hide_index=True)
        if res.empty:
            return

        out = res.copy()
        out["flagged_for_review"] = out["probability"] >= thr
        out["risk_band"] = [sc.risk_band(p, thr) for p in out["probability"]]
        out["estimated_probability"] = [sc.fmt_prob(p) for p in out["probability"]]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Rows scored", f"{len(out):,}")
        k2.metric("Flagged for review", f"{int(out['flagged_for_review'].sum()):,}")
        k3.metric("Share flagged", f"{out['flagged_for_review'].mean():.1%}")
        k4.metric("Mean estimated probability", f"{out['probability'].mean():.1%}")

        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.hist(out["probability"], bins=30, color="#4c72b0")
        ax.axvline(thr, color="#d62728", ls="--", label=f"review threshold {thr:.1%}")
        ax.set_xlabel("Estimated probability"); ax.set_ylabel("Applicants"); ax.legend()
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)

        show = [c for c in ["SK_ID_CURR", "csv_row", "estimated_probability", "risk_band", "flagged_for_review",
                            "main_factors", "warnings"] if c in out.columns]
        st.dataframe(out.sort_values("probability", ascending=False)[show], hide_index=True)
        st.download_button("Download scored results (CSV)",
                           out.drop(columns=["estimated_probability"]).to_csv(index=False),
                           file_name="scored_applicants.csv", mime="text/csv")


with tab_batch:
    render_batch()

# ----------------------------------------------------------------------- about
with tab_about:
    st.header("About the model")
    st.markdown(
        """
**What it does.** Estimates the probability that an applicant will have payment difficulties (the dataset's `TARGET`),
using only information available at application time, and shows which factors pushed the estimate up or down.

**What it is not.** It is not a credit decision. It does not know about the applicant's full situation, it was trained on
one lender's historical data, and it can be wrong in both directions.

**How the number is produced**
1. The application is turned into model inputs (the same feature engineering and preprocessing used in training).
2. A LightGBM model produces a raw risk score.
3. An isotonic calibrator converts the raw score into an estimated probability (the raw score is inflated by class weighting).
4. If the probability is at or above the review threshold, the application is flagged for manual review.
        """
    )
    m = art.metrics
    if m:
        st.subheader("Held-out test results")
        at = m.get("at_chosen_threshold", {})
        cal = m.get("calibration", {})
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("ROC-AUC", f"{m['roc_auc']:.3f}" if "roc_auc" in m else "n/a")
        r2.metric("PR-AUC", f"{m['pr_auc']:.3f}" if "pr_auc" in m else "n/a",
                  help=f"A model with no skill scores about {m.get('no_skill_pr_auc', art.base_rate):.3f}.")
        r3.metric("Recall at threshold", f"{at['recall']:.0%}" if "recall" in at else "n/a",
                  help="Share of real defaulters that the tool flags.")
        r4.metric("Precision at threshold", f"{at['precision']:.0%}" if "precision" in at else "n/a",
                  help="Share of flagged applicants who really had payment difficulties.")
        r5.metric("Calibration error (ECE)", f"{cal.get('calibrated', {}).get('ECE', float('nan')):.3f}",
                  help="Average gap between predicted and observed default rates; lower is better.")
        st.caption(f"Test set: {m.get('n_test', 'n/a'):,} applicants, default rate {m.get('test_default_rate', art.base_rate):.1%}. "
                   "The test set was used once, for the final evaluation only.")
        if at.get("recall") is not None and at["recall"] < 0.6:
            st.warning(f"At the recommended threshold the tool flags only about {at['recall']:.0%} of real defaulters. "
                       "Most defaulters are NOT flagged; lowering the threshold catches more at the price of more false alarms.")

        gaps = m.get("subgroup_gaps", {})
        if gaps:
            st.subheader("Fairness check (subgroup performance)")
            g = pd.DataFrame(gaps).T.rename(columns={
                "recall_gap_max_minus_min": "recall gap (max - min)", "auc_gap_max_minus_min": "AUC gap",
                "approval_rate_gap": "approval-rate gap", "adverse_impact_ratio": "adverse-impact ratio"})
            st.dataframe(g.round(3))
            low = [name for name, v in gaps.items() if v.get("adverse_impact_ratio", 1) < 0.8]
            if low:
                st.warning("Adverse-impact ratio below the common 0.80 warning level for: " + ", ".join(low) +
                           ". Default rates differ between these groups, so this is not automatically unfair, "
                           "but it must be reviewed before any real use.")

    st.subheader("Limitations")
    st.markdown(
        """
- **Selection bias:** the data only contains applicants who were approved; rejected applicants are unknown.
- **Target definition:** "payment difficulties" is not the same as a final write-off.
- **Sensitive inputs:** the current model uses gender and age. Real lenders are often legally restricted from using them;
  retrain without them before any real use and compare performance.
- **Explanations** show what the model relies on, not what causes default.
- **Assumed costs:** the threshold uses an assumed 5:1 cost ratio between a missed defaulter and a false alarm. Replace it
  with the lender's real numbers.
- **Drift:** one historical lender and period; performance and calibration must be re-checked on new data.
        """
    )
    st.subheader("Data source")
    st.markdown("Kaggle competition *Home Credit Default Risk* (Home Credit Group): "
                "https://www.kaggle.com/c/home-credit-default-risk/data - used under the competition terms for this academic project.")

    fig_dir = ROOT / "reports" / "figures"
    shown = [fig_dir / f for f in ("04_roc_pr_curves.png", "04_calibration.png", "04_shap_bar_importance.png",
                                   "04_subgroup_performance.png") if (fig_dir / f).exists()]
    if shown:
        st.subheader("Evaluation figures")
        for img in shown:
            st.image(str(img))
