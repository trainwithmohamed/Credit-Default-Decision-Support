"""Preprocessing and full modeling pipeline builders for Task 3."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import add_features
from src.utils import ID_COL, RANDOM_STATE, TARGET_COL

ENGINEERED_FEATURES = [
    "AGE_YEARS",
    "EMPLOYED_YEARS",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_ANNUITY_RATIO",
    "EXT_SOURCE_MEAN",
]


def split_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) excluding ID and target."""
    excluded = {ID_COL, TARGET_COL}
    feature_df = df[[c for c in df.columns if c not in excluded]]

    numeric_cols = feature_df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    return numeric_cols, categorical_cols


def prepare_model_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes and missing markers before ColumnTransformer.

    Converts pandas StringDtype / category columns to object with np.nan
    and replaces +/-inf in numeric columns with np.nan so scikit-learn
    imputers and encoders behave identically across CSV, Parquet, and UI inputs.
    """
    out = data.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]) and not pd.api.types.is_bool_dtype(out[col]):
            series = out[col].astype("float64")
            out[col] = series.replace([np.inf, -np.inf], np.nan)
        elif pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype("float64")
        else:
            s = out[col].astype("object")
            out[col] = s.where(pd.notna(s), np.nan)
    return out


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build leak-safe ColumnTransformer (fit on training folds only)."""
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def build_model_pipeline(
    estimator: Any,
    sample_X: pd.DataFrame,
    use_feature_engineering: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Assemble full pipeline: optional add_features -> dtype prep -> ColumnTransformer -> model."""
    transformed_sample = add_features(sample_X) if use_feature_engineering else sample_X
    numeric_cols, categorical_cols = split_feature_types(transformed_sample)
    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        scale_numeric=scale_numeric,
    )

    steps: list[tuple[str, Any]] = []
    if use_feature_engineering:
        steps.append(("features", FunctionTransformer(add_features, validate=False)))
    steps.append(("dtype_prep", FunctionTransformer(prepare_model_inputs, validate=False)))
    steps.append(("preprocessor", preprocessor))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def build_feature_schema(X_train: pd.DataFrame) -> dict[str, Any]:
    """Build feature_schema.json metadata strictly from X_train (no test leakage)."""
    numeric_cols, categorical_cols = split_feature_types(X_train)
    columns_meta: dict[str, dict[str, Any]] = {}

    for col in X_train.columns:
        series = X_train[col]
        missing_rate = round(float(series.isna().mean()), 4)
        if col in numeric_cols:
            clean = series.dropna().astype("float64")
            columns_meta[col] = {
                "kind": "numeric",
                "pandas_dtype": str(series.dtype),
                "missing_rate_train": missing_rate,
                "min": float(clean.min()) if len(clean) else None,
                "max": float(clean.max()) if len(clean) else None,
                "median": float(clean.median()) if len(clean) else None,
                "mean": float(clean.mean()) if len(clean) else None,
                "p01": float(clean.quantile(0.01)) if len(clean) else None,
                "p99": float(clean.quantile(0.99)) if len(clean) else None,
            }
        else:
            clean = series.dropna().astype(str)
            mode_vals = clean.mode()
            columns_meta[col] = {
                "kind": "categorical",
                "pandas_dtype": str(series.dtype),
                "missing_rate_train": missing_rate,
                "allowed_values": sorted(clean.unique().tolist()),
                "mode": str(mode_vals.iloc[0]) if len(mode_vals) else None,
            }

    return {
        "schema_version": "1.0",
        "target_column": TARGET_COL,
        "id_column": ID_COL,
        "random_state": RANDOM_STATE,
        "n_raw_features": len(X_train.columns),
        "raw_feature_names": X_train.columns.tolist(),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "engineered_features": ENGINEERED_FEATURES,
        "columns": columns_meta,
    }
