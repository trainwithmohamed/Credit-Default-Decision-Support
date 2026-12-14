"""SHAP / plain-language explanation helpers (also importable by the Task 5 app)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

FRIENDLY = {
    "EXT_SOURCE_1": "external credit score 1",
    "EXT_SOURCE_2": "external credit score 2",
    "EXT_SOURCE_3": "external credit score 3",
    "EXT_SOURCE_MEAN": "average external credit score",
    "AGE_YEARS": "age",
    "DAYS_BIRTH": "age",
    "EMPLOYED_YEARS": "years employed",
    "DAYS_EMPLOYED": "years employed",
    "DAYS_EMPLOYED_ANOM": "no-employment-record flag",
    "CREDIT_INCOME_RATIO": "loan size relative to income",
    "ANNUITY_INCOME_RATIO": "yearly repayment relative to income",
    "CREDIT_ANNUITY_RATIO": "loan length proxy (credit / annuity)",
    "AMT_CREDIT": "loan amount",
    "AMT_ANNUITY": "yearly repayment amount",
    "AMT_GOODS_PRICE": "price of the goods financed",
    "AMT_INCOME_TOTAL": "income",
    "CODE_GENDER": "gender",
    "NAME_EDUCATION_TYPE": "education level",
    "NAME_INCOME_TYPE": "income type",
    "NAME_CONTRACT_TYPE": "loan type",
    "NAME_FAMILY_STATUS": "family status",
    "NAME_HOUSING_TYPE": "housing type",
    "OCCUPATION_TYPE": "occupation",
    "ORGANIZATION_TYPE": "employer type",
    "DAYS_ID_PUBLISH": "years since ID was issued",
    "DAYS_REGISTRATION": "years since registration",
    "DAYS_LAST_PHONE_CHANGE": "years since last phone change",
    "REGION_RATING_CLIENT_W_CITY": "region rating (with city)",
    "REGION_RATING_CLIENT": "region rating",
    "FLAG_OWN_CAR": "owns a car",
    "FLAG_OWN_REALTY": "owns real estate",
    "OWN_CAR_AGE": "age of the car",
    "DEF_30_CNT_SOCIAL_CIRCLE": "defaults in social circle (30 days)",
    "DEF_60_CNT_SOCIAL_CIRCLE": "defaults in social circle (60 days)",
    "OBS_30_CNT_SOCIAL_CIRCLE": "observations in social circle (30 days)",
    "OBS_60_CNT_SOCIAL_CIRCLE": "observations in social circle (60 days)",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "credit-bureau enquiries (last year)",
    "CNT_CHILDREN": "number of children",
    "CNT_FAM_MEMBERS": "family size",
}


def friendly(col: str) -> str:
    return FRIENDLY.get(col, col.replace("_", " ").lower())


def build_feature_map(pipe) -> list[tuple[str, str, str | None]]:
    """For every column coming out of the ColumnTransformer: (out_name, raw_column, category|None)."""
    pre = pipe.named_steps["preprocessor"]
    num_cols = list(pre.transformers_[0][2])
    cat_cols = list(pre.transformers_[1][2])
    fmap = [(c, c, None) for c in num_cols]
    if cat_cols:
        enc = pre.named_transformers_["cat"].named_steps["encoder"]
        for col, cats in zip(cat_cols, enc.categories_):
            fmap += [(f"{col}={cat}", col, str(cat)) for cat in cats]
    return fmap


def transform_features(pipe, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (Z, raw_view).

    Z        = model input matrix (imputed / scaled / one-hot) with readable column names.
    raw_view = the same rows after `add_features` + dtype prep, BEFORE imputation/scaling,
               so numeric values are human readable (years, currency, ratios).
    """
    fmap = build_feature_map(pipe)
    Z = pipe[:-1].transform(X)
    if hasattr(Z, "toarray"):
        Z = Z.toarray()
    Z = pd.DataFrame(np.asarray(Z, dtype="float64"), columns=[m[0] for m in fmap], index=X.index)
    raw_view = pipe[:2].transform(X)
    return Z, raw_view


def build_explainer(pipe) -> shap.TreeExplainer:
    """TreeExplainer for the LightGBM step. Explains the raw boosted score (log-odds)."""
    return shap.TreeExplainer(pipe.named_steps["model"])


def positive_class_shap(explainer, Z: pd.DataFrame) -> tuple[np.ndarray, float]:
    sv = explainer.shap_values(Z)
    base = explainer.expected_value
    if isinstance(sv, list):          # older shap: one array per class
        sv, base = sv[1], np.ravel(base)[1]
    else:
        sv = np.asarray(sv)
        if sv.ndim == 3:              # (n, features, classes)
            sv, base = sv[:, :, 1], np.ravel(base)[1]
        else:
            base = float(np.ravel(base)[-1])
    return sv, float(base)


def aggregate_to_raw(sv: np.ndarray, fmap) -> pd.DataFrame:
    """Sum SHAP values of one-hot columns back to their raw column."""
    raw_cols = list(dict.fromkeys(m[1] for m in fmap))
    out = np.zeros((sv.shape[0], len(raw_cols)))
    idx = {c: i for i, c in enumerate(raw_cols)}
    for j, (_, raw, _) in enumerate(fmap):
        out[:, idx[raw]] += sv[:, j]
    return pd.DataFrame(out, columns=raw_cols)


def _fmt_value(col: str, val) -> str:
    if pd.isna(val):
        return "missing"
    if isinstance(val, (int, float, np.number)):
        if col.startswith("DAYS_") and col != "DAYS_EMPLOYED_ANOM":
            return f"about {abs(val) / 365.25:.1f} years"
        if abs(val) >= 1000:
            return f"{val:,.0f}"
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(val)


def top_reasons(shap_row: np.ndarray, fmap, raw_row: pd.Series, k: int = 5) -> list[dict]:
    """Top-k raw-column contributions for ONE applicant."""
    agg = aggregate_to_raw(shap_row.reshape(1, -1), fmap).iloc[0]
    reasons = []
    for col in agg.abs().sort_values(ascending=False).index[:k]:
        reasons.append({
            "feature": col,
            "label": friendly(col),
            "value": _fmt_value(col, raw_row.get(col, np.nan)),
            "shap": float(agg[col]),
            "direction": "raises risk" if agg[col] > 0 else "lowers risk",
        })
    return reasons


def plain_language(reasons, probability, flagged):
    verdict = "flagged as HIGH risk" if flagged else "not flagged (lower risk)"
    shown = "<1%" if probability < 0.01 else f"{probability:.1%}"
    parts = [f"Estimated risk {shown} - {verdict}. Main factors: "]
    parts.append("; ".join(f"{r['label']} ({r['value']}) {r['direction']}" for r in reasons) + ".")
    return "".join(parts)
