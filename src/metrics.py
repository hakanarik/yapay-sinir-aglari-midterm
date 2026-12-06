"""Explicit, consistent evaluation for inner CV and outer CV.

AP uses sklearn average_precision_score (not trapezoidal PR-AUC).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

METRIC_NAMES = (
    "ap", "roc_auc", "accuracy", "precision", "sensitivity",
    "specificity", "f1", "balanced_accuracy",
)


def binary_metrics(y_true, p_positive, threshold: float = 0.5) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=int).reshape(-1)
    prob = np.asarray(p_positive, dtype=float).reshape(-1)
    if len(truth) != len(prob) or set(np.unique(truth)) != {0, 1}:
        raise ValueError("Binary metrics require both classes and aligned predictions")
    if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
        raise ValueError("Predicted probabilities must be within [0, 1]")
    hard = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, hard, labels=[0, 1]).ravel()
    return {
        "ap": float(average_precision_score(truth, prob)),
        "roc_auc": float(roc_auc_score(truth, prob)),
        "accuracy": float(accuracy_score(truth, hard)),
        "precision": float(precision_score(truth, hard, zero_division=0)),
        "sensitivity": float(recall_score(truth, hard, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(truth, hard, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, hard)),
    }


def summarize_outer(outer_results: pd.DataFrame) -> pd.DataFrame:
    """Sample SD ddof=1 over the 3 OUTER evaluation folds only."""
    required = {"method", "outer_fold", *METRIC_NAMES}
    if not required.issubset(outer_results.columns):
        raise ValueError("Missing columns for outer summary")
    if outer_results.groupby("method")["outer_fold"].nunique().ne(3).any():
        raise ValueError("Each method must have exactly 3 outer folds")
    rows = []
    for method, frame in outer_results.groupby("method", sort=False):
        row = {"method": method, "n_outer_folds": 3}
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = float(frame[metric].mean())
            row[f"{metric}_sd"] = float(frame[metric].std(ddof=1))
        row["train_seconds_mean"] = float(frame["train_seconds"].mean())
        rows.append(row)
    return pd.DataFrame(rows)
