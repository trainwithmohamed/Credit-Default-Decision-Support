"""Feature engineering helpers for Credit Default Decision Support.

Apply the same function to training, validation, test, and app input data.
Do not pass TARGET as a feature. The function preserves input columns.
"""
import numpy as np
import pandas as pd


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with application-time engineered features."""
    out = data.copy()

    if "DAYS_BIRTH" in out.columns:
        out["AGE_YEARS"] = out["DAYS_BIRTH"].abs() / 365.25

    if "DAYS_EMPLOYED" in out.columns:
        out["EMPLOYED_YEARS"] = out["DAYS_EMPLOYED"].abs() / 365.25

    def ratio(num_col, den_col, new_col):
        if num_col in out.columns and den_col in out.columns:
            denominator = out[den_col].replace(0, np.nan)
            out[new_col] = out[num_col] / denominator

    ratio("AMT_CREDIT", "AMT_INCOME_TOTAL", "CREDIT_INCOME_RATIO")
    ratio("AMT_ANNUITY", "AMT_INCOME_TOTAL", "ANNUITY_INCOME_RATIO")
    ratio("AMT_CREDIT", "AMT_ANNUITY", "CREDIT_ANNUITY_RATIO")

    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in out.columns]
    if ext_cols:
        out["EXT_SOURCE_MEAN"] = out[ext_cols].mean(axis=1)

    return out
