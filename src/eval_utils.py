"""Evaluation helpers for Task 4 (metrics, thresholds, calibration, subgroups)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.utils import ID_COL, RANDOM_STATE, TARGET_COL, load_clean_data, resolve_clean_data_path


def load_split(root):
    """Re-create Task 3's stratified 80/20 split (same code, same seed => same rows)."""
    df = load_clean_data(resolve_clean_data_path(root))
    y = df[TARGET_COL].astype("int64")
    X = df.drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def metrics_at_threshold(y_true, score, thr: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "false_positive_rate": fp / (tn + fp) if (tn + fp) else np.nan,
        "flag_rate": pred.mean(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def threshold_table(y_true, score, thresholds, cost_fn: float, cost_fp: float) -> pd.DataFrame:
    """Vectorised metrics for many thresholds (sorted-score counting, no per-threshold sklearn calls)."""
    y = np.asarray(y_true)
    s = np.asarray(score, dtype="float64")
    th = np.asarray(thresholds, dtype="float64")
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    fn = np.searchsorted(pos, th, side="left")      # positives scored below the threshold
    tp = len(pos) - fn
    tn = np.searchsorted(neg, th, side="left")      # negatives scored below the threshold
    fp = len(neg) - tn
    n = len(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = tp / len(pos)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return pd.DataFrame({
        "threshold": th, "accuracy": (tp + tn) / n, "precision": precision, "recall": recall, "f1": f1,
        "specificity": tn / len(neg), "false_positive_rate": fp / len(neg), "flag_rate": (tp + fp) / n,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "expected_cost_per_applicant": (cost_fn * fn + cost_fp * fp) / n,
    })


def best_cost_threshold(y_true, score, cost_fn: float, cost_fp: float, grid=None) -> float:
    grid = np.linspace(0.01, 0.90, 400) if grid is None else grid
    tab = threshold_table(y_true, score, grid, cost_fn, cost_fp)
    return float(tab.loc[tab["expected_cost_per_applicant"].idxmin(), "threshold"])


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE with equal-count (quantile) bins."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    order = np.argsort(prob)
    bins = np.array_split(order, n_bins)
    n = len(prob)
    return float(sum(len(b) / n * abs(y_true[b].mean() - prob[b].mean()) for b in bins if len(b)))


def subgroup_table(groups: pd.Series, y_true, score, thr: float, min_n: int = 200) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    score = np.asarray(score)
    groups = pd.Series(groups).reset_index(drop=True)
    rows = []
    for g in groups.dropna().unique():
        mask = (groups == g).to_numpy()
        if mask.sum() < min_n:
            continue
        yt, sc = y_true[mask], score[mask]
        m = metrics_at_threshold(yt, sc, thr)
        auc = roc_auc_score(yt, sc) if len(np.unique(yt)) == 2 else np.nan
        rows.append({
            "group": g,
            "n": int(mask.sum()),
            "default_rate": yt.mean(),
            "roc_auc": auc,
            "recall_tpr": m["recall"],
            "false_positive_rate": m["false_positive_rate"],
            "precision": m["precision"],
            "flag_rate": m["flag_rate"],
            "approval_rate": 1 - m["flag_rate"],
        })
    return pd.DataFrame(rows)


def gap_summary(tab: pd.DataFrame) -> dict:
    """Headline fairness gaps across the groups of one subgroup table."""
    return {
        "recall_gap_max_minus_min": float(tab["recall_tpr"].max() - tab["recall_tpr"].min()),
        "auc_gap_max_minus_min": float(tab["roc_auc"].max() - tab["roc_auc"].min()),
        "approval_rate_gap": float(tab["approval_rate"].max() - tab["approval_rate"].min()),
        "adverse_impact_ratio": float(tab["approval_rate"].min() / tab["approval_rate"].max()),
    }
