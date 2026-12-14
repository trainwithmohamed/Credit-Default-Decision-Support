"""Scoring, validation and explanation logic for the Task 5 Streamlit app.

Keeping this out of app/app.py makes it testable and reusable.

Pipeline contract (from Tasks 3 and 4)
--------------------------------------
    X (raw columns, same schema as models/feature_schema.json)
      -> credit_pipeline.joblib .predict_proba(X)[:, 1]      = raw boosted score
      -> calibrator.joblib .predict(raw)                      = estimated probability
      -> flag as high risk if probability >= threshold
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.explain import (
    aggregate_to_raw,
    build_explainer,
    build_feature_map,
    friendly,
    positive_class_shap,
    transform_features,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

DAYS_PER_YEAR = 365.25
EMPLOYMENT_PLACEHOLDER = 365243        # Task 1: "no employment record" placeholder in the raw data
PROB_FLOOR = 0.005                     # isotonic calibration can output exactly 0 -> never show "0.0%"
DEFAULT_BASE_RATE = 0.0807             # overall default rate in the training data (Task 1)
MAX_BATCH_ROWS = 2000

# Columns that describe protected / sensitive characteristics (Task 1 flagged these).
SENSITIVE_RAW = {"CODE_GENDER", "DAYS_BIRTH", "AGE_YEARS", "NAME_FAMILY_STATUS"}

# Friendlier names than src/explain.FRIENDLY for columns that file does not cover.
EXTRA_FRIENDLY = {
    "AMT_REQ_CREDIT_BUREAU_HOUR": "credit-bureau enquiries (last hour)",
    "AMT_REQ_CREDIT_BUREAU_DAY": "credit-bureau enquiries (last day)",
    "AMT_REQ_CREDIT_BUREAU_WEEK": "credit-bureau enquiries (last week)",
    "AMT_REQ_CREDIT_BUREAU_MON": "credit-bureau enquiries (last month)",
    "AMT_REQ_CREDIT_BUREAU_QRT": "credit-bureau enquiries (last quarter)",
    "REGION_POPULATION_RELATIVE": "population density of the region",
    "HOUR_APPR_PROCESS_START": "hour of application",
    "WEEKDAY_APPR_PROCESS_START": "weekday of application",
    "NAME_TYPE_SUITE": "who accompanied the applicant",
    "FLAG_DOCUMENT_3": "document 3 provided",
    "FLAG_EMP_PHONE": "employer phone provided",
    "FLAG_WORK_PHONE": "work phone provided",
    "REG_CITY_NOT_WORK_CITY": "work city differs from registered city",
    "REG_CITY_NOT_LIVE_CITY": "living city differs from registered city",
    "TOTALAREA_MODE": "total area of the dwelling",
}


def label_for(col: str) -> str:
    return EXTRA_FRIENDLY.get(col) or friendly(col)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
@dataclass
class Artifacts:
    pipe: object
    calibrator: object
    explainer: object
    schema: dict
    threshold_cfg: dict
    metrics: dict
    fmap: list
    base_rate: float
    load_warnings: list = field(default_factory=list)

    @property
    def raw_columns(self) -> list[str]:
        return list(self.schema["raw_feature_names"])

    @property
    def default_threshold(self) -> float:
        return float(self.threshold_cfg["threshold_calibrated_probability"])


REQUIRED_FILES = ["credit_pipeline.joblib", "calibrator.joblib", "feature_schema.json", "threshold.json"]


def load_artifacts(models_dir: Path = MODELS_DIR, reports_dir: Path = REPORTS_DIR) -> Artifacts:
    missing = [f for f in REQUIRED_FILES if not (models_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files in {models_dir}: {', '.join(missing)}. "
            "Run notebooks 03 and 04 first, or copy the files from Tasks 3 and 4."
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe = joblib.load(models_dir / "credit_pipeline.joblib")
        calibrator = joblib.load(models_dir / "calibrator.joblib")
    load_warnings = sorted({str(w.message).split("\n")[0] for w in caught if "version" in str(w.message).lower()})

    explainer = None
    explainer_path = models_dir / "shap_explainer.joblib"
    if explainer_path.exists():
        try:
            explainer = joblib.load(explainer_path)
        except Exception as exc:  # version mismatch etc. -> rebuild from the pipeline's model
            load_warnings.append(f"shap_explainer.joblib could not be loaded ({type(exc).__name__}); rebuilt from the model.")
    if explainer is None:
        explainer = build_explainer(pipe)

    schema = json.loads((models_dir / "feature_schema.json").read_text(encoding="utf-8"))
    threshold_cfg = json.loads((models_dir / "threshold.json").read_text(encoding="utf-8"))

    metrics: dict = {}
    metrics_path = reports_dir / "04_metrics_summary.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    return Artifacts(
        pipe=pipe,
        calibrator=calibrator,
        explainer=explainer,
        schema=schema,
        threshold_cfg=threshold_cfg,
        metrics=metrics,
        fmap=build_feature_map(pipe),
        base_rate=float(metrics.get("test_default_rate", DEFAULT_BASE_RATE)),
        load_warnings=load_warnings,
    )


# --------------------------------------------------------------------------------------
# Building the model input (must match models/feature_schema.json exactly)
# --------------------------------------------------------------------------------------
def typical_values(schema: dict) -> dict:
    """Training-set median (numeric) / mode (categorical) for every raw column."""
    out = {}
    for col, meta in schema["columns"].items():
        if meta["kind"] == "numeric":
            out[col] = meta["median"] if meta.get("median") is not None else np.nan
        else:
            out[col] = meta["mode"] if meta.get("mode") is not None else np.nan
    return out


def apply_cleaning_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Re-apply the Task 1 cleaning rules to raw-format input (e.g. a CSV copied from the Kaggle file)."""
    out = df.copy()
    if "DAYS_EMPLOYED" in out.columns:
        days = pd.to_numeric(out["DAYS_EMPLOYED"], errors="coerce")
        anom = days == EMPLOYMENT_PLACEHOLDER
        out["DAYS_EMPLOYED"] = days.mask(anom)
        if "DAYS_EMPLOYED_ANOM" in out.columns:
            prev = pd.to_numeric(out["DAYS_EMPLOYED_ANOM"], errors="coerce").fillna(0).astype(int)
        else:
            prev = pd.Series(0, index=out.index)
        out["DAYS_EMPLOYED_ANOM"] = (prev | anom.astype(int)).astype(int)
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) in ("str", "string", "category"):
            s = out[col].astype("object")
            out[col] = s.where(~s.isin(["XNA", "Unknown"]), np.nan)
    return out


def frame_from_input(df_in: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Full model-input frame: provided columns are used as given, every other column gets the typical value.

    A provided column holding NaN/None stays missing (the pipeline imputes it exactly as in training).
    """
    cols = list(schema["raw_feature_names"])
    typ = typical_values(schema)
    base = pd.DataFrame([typ] * len(df_in), columns=cols, index=range(len(df_in)))
    src = df_in.reset_index(drop=True)
    for c in cols:
        if c in src.columns:
            base[c] = src[c].to_numpy()
    for c in cols:
        if schema["columns"][c]["kind"] == "numeric":
            base[c] = pd.to_numeric(base[c], errors="coerce").astype("float64")
        else:
            s = base[c].astype("object")
            base[c] = s.where(s.notna(), np.nan)
    return base


def frame_from_record(record: dict, schema: dict) -> pd.DataFrame:
    return frame_from_input(pd.DataFrame([record]), schema)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate_frame(X: pd.DataFrame, schema: dict) -> tuple[list[list[str]], list[list[str]]]:
    """Return (errors, warnings) per row. Rows with errors must not be scored."""
    n = len(X)
    errors: list[list[str]] = [[] for _ in range(n)]
    warns: list[list[str]] = [[] for _ in range(n)]

    def flag(mask, bucket, msg):
        for i in np.flatnonzero(np.asarray(mask)):
            bucket[i].append(msg)

    def num(col):
        return X[col] if col in X.columns else pd.Series(np.nan, index=X.index)

    income, credit, annuity, goods = num("AMT_INCOME_TOTAL"), num("AMT_CREDIT"), num("AMT_ANNUITY"), num("AMT_GOODS_PRICE")
    age = -num("DAYS_BIRTH") / DAYS_PER_YEAR
    employed_years = -num("DAYS_EMPLOYED") / DAYS_PER_YEAR

    flag(income.isna() | (income <= 0), errors, "Income must be a positive number.")
    flag(credit.isna() | (credit <= 0), errors, "Loan amount must be a positive number.")
    flag(annuity.isna() | (annuity <= 0), errors, "Yearly repayment (annuity) must be a positive number.")
    flag(goods.notna() & (goods <= 0), errors, "Price of goods must be positive when given.")
    flag((annuity > credit) & (credit > 0), errors, "Yearly repayment cannot be larger than the whole loan amount.")
    flag(age.isna() | (age < 18) | (age > 100), errors, "Age must be between 18 and 100 years (DAYS_BIRTH is negative days).")
    flag(num("DAYS_EMPLOYED") > 0, errors, "DAYS_EMPLOYED must be negative days (or empty).")
    flag(employed_years.notna() & age.notna() & (employed_years > (age - 14)), errors,
         "Years employed is longer than the applicant's possible working life.")
    for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        v = num(c)
        flag(v.notna() & ((v < 0) | (v > 1)), errors, f"{c} must be between 0 and 1 (or empty).")
    for c in ("DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE"):
        flag(num(c) > 0, errors, f"{c} must be negative days (or empty).")
    flag(num("CNT_CHILDREN") < 0, errors, "Number of children cannot be negative.")
    for c in ("REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"):
        v = num(c)
        flag(v.notna() & ~v.isin([1, 2, 3]), errors, f"{c} must be 1, 2 or 3.")

    # --- warnings: usable, but the estimate may be less reliable -------------------------
    ratio = credit / income.replace(0, np.nan)
    flag(ratio > 15, warns, "Loan is more than 15x the yearly income (very unusual).")
    term = credit / annuity.replace(0, np.nan)
    flag((term < 6) | (term > 60), warns, "Loan amount / yearly repayment is outside the usual range (6-60).")
    for col in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "DAYS_BIRTH", "DAYS_EMPLOYED"):
        meta = schema["columns"].get(col)
        if not meta or meta.get("min") is None or col not in X.columns:
            continue
        v = X[col]
        flag(v.notna() & ((v < meta["min"]) | (v > meta["max"])), warns,
             f"{label_for(col).capitalize()} is outside the range seen in training data - treat the estimate with caution.")
    for col, meta in schema["columns"].items():
        if meta["kind"] != "categorical" or col not in X.columns:
            continue
        allowed = set(meta.get("allowed_values", []))
        v = X[col].astype("object")
        flag(v.notna() & ~v.astype(str).isin(allowed), warns,
             f"{label_for(col).capitalize()}: value not seen in training (it will be ignored by the model).")
    return errors, warns


# --------------------------------------------------------------------------------------
# Scoring, bands, explanations
# --------------------------------------------------------------------------------------
def score_frame(art: Artifacts, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    raw = art.pipe.predict_proba(X)[:, 1]
    prob = np.clip(np.asarray(art.calibrator.predict(raw), dtype="float64"), 0.0, 1.0)
    return raw, prob


def fmt_prob(p: float) -> str:
    return "<1%" if p < 0.01 else f"{p:.1%}"


def risk_band(p: float, thr: float) -> str:
    """Bands are anchored on the decision threshold so they move with the slider."""
    if p >= thr:
        return "High - flag for review"
    if p >= 0.5 * thr:
        return "Moderate"
    return "Low"


def cost_ratio_for_threshold(thr: float) -> float:
    """For a calibrated probability, the cost-optimal threshold is 1 / (1 + FN:FP cost ratio)."""
    return (1.0 - thr) / thr if thr > 0 else float("inf")


def explain_frame(art: Artifacts, X: pd.DataFrame):
    Z, raw_view = transform_features(art.pipe, X)
    sv, base = positive_class_shap(art.explainer, Z)
    return Z, raw_view, sv, base


def _fmt_value(col: str, val) -> str:
    if val is None or (not isinstance(val, (list, tuple, np.ndarray)) and pd.isna(val)):
        return "not provided"
    if isinstance(val, (int, float, np.number)):
        if col.startswith("DAYS_") and col != "DAYS_EMPLOYED_ANOM":
            return f"about {abs(val) / DAYS_PER_YEAR:.1f} years"
        if col == "DAYS_EMPLOYED_ANOM":
            return "yes" if val >= 0.5 else "no"
        if abs(val) >= 1000:
            return f"{val:,.0f}"
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(val)


def reasons_for_row(art: Artifacts, shap_row: np.ndarray, raw_row: pd.Series, k: int = 6) -> list[dict]:
    """Top-k contributions for one applicant, one-hot columns summed back and duplicates merged.

    AGE_YEARS and DAYS_BIRTH (and the employment pair) describe the same thing, so they are merged by label.
    """
    agg = aggregate_to_raw(shap_row.reshape(1, -1), art.fmap).iloc[0]
    merged: dict[str, dict] = {}
    for col, val in agg.items():
        lab = label_for(col)
        item = merged.setdefault(lab, {"feature": col, "label": lab, "shap": 0.0, "value": None,
                                       "sensitive": False, "_best": 0.0})
        item["shap"] += float(val)
        item["sensitive"] = item["sensitive"] or col in SENSITIVE_RAW
        if abs(val) >= item["_best"]:                     # show the value of the most influential column
            item["_best"], item["feature"] = abs(val), col
            item["value"] = _fmt_value(col, raw_row.get(col, np.nan))
    out = sorted(merged.values(), key=lambda d: abs(d["shap"]), reverse=True)[:k]
    for d in out:
        d.pop("_best", None)
        d["direction"] = "raises risk" if d["shap"] > 0 else "lowers risk"
    return out


def reasons_sentence(reasons: list[dict], n: int = 3) -> str:
    top = reasons[:n]
    up = [f"{r['label']} ({r['value']})" for r in top if r["shap"] > 0]
    down = [f"{r['label']} ({r['value']})" for r in top if r["shap"] <= 0]
    parts = []
    if up:
        parts.append("Raising the risk: " + "; ".join(up) + ".")
    if down:
        parts.append("Lowering the risk: " + "; ".join(down) + ".")
    return " ".join(parts)


# --------------------------------------------------------------------------------------
# Batch scoring
# --------------------------------------------------------------------------------------
REQUIRED_BATCH_COLUMNS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_BIRTH"]
RECOMMENDED_BATCH_COLUMNS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_EMPLOYED"]


def batch_column_report(df: pd.DataFrame, schema: dict) -> dict:
    cols = set(df.columns)
    known = set(schema["raw_feature_names"]) | {"SK_ID_CURR", "TARGET"}
    return {
        "missing_required": [c for c in REQUIRED_BATCH_COLUMNS if c not in cols],
        "missing_recommended": [c for c in RECOMMENDED_BATCH_COLUMNS if c not in cols],
        "unknown": sorted(c for c in cols if c not in known),
    }


def score_batch(art: Artifacts, df_raw: pd.DataFrame, with_reasons: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score a raw-format CSV. Returns (results for valid rows, problems for rejected rows).

    The result keeps the calibrated probability; flags / bands are derived from the threshold in the UI
    so the slider can change them without re-scoring.
    """
    df_in = apply_cleaning_rules(df_raw.reset_index(drop=True))
    X = frame_from_input(df_in, art.schema)
    errors, warns = validate_frame(X, art.schema)
    row_no = np.arange(len(X)) + 2                        # CSV line number (header is line 1)

    bad = [i for i, e in enumerate(errors) if e]
    problems = pd.DataFrame({"csv_row": row_no[bad], "problem": [" | ".join(errors[i]) for i in bad]})
    good = [i for i in range(len(X)) if not errors[i]]
    if not good:
        return pd.DataFrame(), problems

    Xg = X.iloc[good].reset_index(drop=True)
    raw, prob = score_frame(art, Xg)
    res = pd.DataFrame({"csv_row": row_no[good]})
    if "SK_ID_CURR" in df_in.columns:
        res.insert(0, "SK_ID_CURR", df_in["SK_ID_CURR"].iloc[good].to_numpy())
    res["probability"] = prob
    res["warnings"] = [" | ".join(warns[i]) for i in good]
    if with_reasons:
        _, raw_view, sv, _ = explain_frame(art, Xg)
        res["main_factors"] = [reasons_sentence(reasons_for_row(art, sv[i], raw_view.iloc[i], k=4), n=3)
                               for i in range(len(Xg))]
    return res, problems


def batch_template(schema: dict) -> pd.DataFrame:
    """Two example rows in raw-dataset format (DAYS_* are negative days)."""
    rows = [
        {"SK_ID_CURR": 900001, "NAME_CONTRACT_TYPE": "Cash loans", "CODE_GENDER": "F", "FLAG_OWN_CAR": "N",
         "FLAG_OWN_REALTY": "Y", "CNT_CHILDREN": 1, "AMT_INCOME_TOTAL": 150000, "AMT_CREDIT": 500000,
         "AMT_ANNUITY": 25000, "AMT_GOODS_PRICE": 450000, "NAME_INCOME_TYPE": "Working",
         "NAME_EDUCATION_TYPE": "Secondary / secondary special", "NAME_FAMILY_STATUS": "Married",
         "DAYS_BIRTH": -14600, "DAYS_EMPLOYED": -1800, "DAYS_ID_PUBLISH": -2500,
         "REGION_RATING_CLIENT_W_CITY": 2, "EXT_SOURCE_1": 0.50, "EXT_SOURCE_2": 0.57, "EXT_SOURCE_3": 0.54},
        {"SK_ID_CURR": 900002, "NAME_CONTRACT_TYPE": "Cash loans", "CODE_GENDER": "M", "FLAG_OWN_CAR": "Y",
         "FLAG_OWN_REALTY": "N", "CNT_CHILDREN": 0, "AMT_INCOME_TOTAL": 110000, "AMT_CREDIT": 900000,
         "AMT_ANNUITY": 40000, "AMT_GOODS_PRICE": 800000, "NAME_INCOME_TYPE": "Working",
         "NAME_EDUCATION_TYPE": "Lower secondary", "NAME_FAMILY_STATUS": "Single / not married",
         "DAYS_BIRTH": -9500, "DAYS_EMPLOYED": -300, "DAYS_ID_PUBLISH": -900,
         "REGION_RATING_CLIENT_W_CITY": 3, "EXT_SOURCE_1": None, "EXT_SOURCE_2": 0.30, "EXT_SOURCE_3": 0.28},
    ]
    tpl = pd.DataFrame(rows)
    keep = [c for c in tpl.columns if c == "SK_ID_CURR" or c in schema["raw_feature_names"]]
    return tpl[keep]
