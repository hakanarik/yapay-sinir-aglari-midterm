"""Stage 4.2: descriptive independent-test assessment AFTER verified Git prediction lock.

This module contains scoring/reporting helpers. No model training, model selection,
threshold tuning or modification of any Stage 4.1 file is performed here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.data import LABEL_MAP, EXPECTED_COLUMNS
from src.final_models import split_indices, validate_prediction_table
from src.metrics import METRIC_NAMES, binary_metrics

PRIMARY_SEED = 31435
SEEDS = (31435, 31436, 31437)
THRESHOLD = 0.5
BOOTSTRAP_SEED = 31438
BOOTSTRAP_REPETITIONS = 2000  # >= 1,000 per syllabus
OUTPUTS = (
    "results/test_metrics.csv",
    "results/seed_stability_results.csv",
    "results/seed_stability_summary.csv",
    "results/bootstrap_confidence_intervals.csv",
    "results/test_confusion_matrices.csv",
    "results/test_error_analysis.csv",
    "results/test_error_cases.csv",
    "figures/test_confusion_matrices.png",
    "figures/test_roc_curves.png",
    "figures/test_precision_recall_curves.png",
    "figures/test_seed_stability.png",
)
EVAL_MANIFEST = "results/stage4/evaluation_manifest.json"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_test_labels_only(raw_csv: Path, test_indices: np.ndarray) -> np.ndarray:
    """TEST LABEL ACCESS: caller MUST first verify the Git lock.

    Avoid loading unnecessary test features or accessing development labels.
    Returns labels in the exact order of locked test indices.
    """
    wanted = set(map(int, test_indices))
    if len(wanted) != len(test_indices) or len(wanted) != 824:
        raise ValueError("Expected 824 unique independent test indices")
    found: dict[int, int] = {}
    with raw_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader)
        if tuple(header) != EXPECTED_COLUMNS:
            raise ValueError("Raw dataset schema differs from the frozen version")
        y_position = header.index("y")
        for row_index, row in enumerate(reader):
            if row_index in wanted:
                label = row[y_position]
                if label not in LABEL_MAP:
                    raise ValueError(f"Unexpected target label on row {row_index}")
                found[row_index] = LABEL_MAP[label]
    if set(found) != wanted:
        raise ValueError("Test labels do not match the frozen test indices")
    return np.asarray([found[int(i)] for i in test_indices], dtype=np.int64)


def bootstrap_percentile_ci(y_true, probability, *, repetitions=BOOTSTRAP_REPETITIONS,
                            seed=BOOTSTRAP_SEED) -> pd.DataFrame:
    """Paired nonparametric bootstrap; skip resamples containing only one class."""
    if repetitions < 1000:
        raise ValueError("At least 1,000 valid bootstrap repetitions are required")
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    point = binary_metrics(y, p, THRESHOLD)
    rng = np.random.default_rng(seed)
    values = {key: [] for key in ("ap", "roc_auc", "f1")}
    attempts = 0
    max_attempts = repetitions * 25
    while len(values["ap"]) < repetitions:
        if attempts >= max_attempts:
            raise ValueError("Could not obtain sufficient two-class bootstrap samples")
        attempts += 1
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        stats = binary_metrics(y[idx], p[idx], THRESHOLD)
        for key in values:
            values[key].append(stats[key])
    return pd.DataFrame([{
        "metric": key,
        "point_estimate": point[key],
        "ci_95_lower": float(np.percentile(vals, 2.5)),
        "ci_95_upper": float(np.percentile(vals, 97.5)),
        "bootstrap_valid_repetitions": repetitions,
        "bootstrap_attempts": attempts,
        "bootstrap_seed": seed,
        "ci_method": "paired nonparametric percentile bootstrap",
    } for key, vals in values.items()])


def evaluate_tables(predictions: pd.DataFrame, y_test: np.ndarray):
    """All models scored with identical y and the frozen 0.50 classification threshold."""
    if len(predictions) != len(y_test):
        raise ValueError("Prediction/label length mismatch")
    descriptions = [(f"MLP seed {seed}", f"mlp_probability_seed_{seed}") for seed in SEEDS]
    descriptions += [("Logistic Regression", "logistic_probability"),
                     ("DummyClassifier", "dummy_probability")]
    metrics_rows = []
    confusion_rows = []
    for label, col in descriptions:
        p = predictions[col].to_numpy(dtype=float)
        score = binary_metrics(y_test, p, THRESHOLD)
        metrics_rows.append({"model": label, "primary": label == f"MLP seed {PRIMARY_SEED}",
                             "n_test": len(y_test), "positive_count": int(np.sum(y_test)),
                             "threshold": THRESHOLD, **score})
        tn, fp, fn, tp = confusion_matrix(y_test, (p >= THRESHOLD).astype(int), labels=[0, 1]).ravel()
        confusion_rows.append({"model": label, "tn": int(tn), "fp": int(fp),
                               "fn": int(fn), "tp": int(tp)})
    metrics_frame = pd.DataFrame(metrics_rows)
    cm_frame = pd.DataFrame(confusion_rows)
    seeds = metrics_frame.iloc[:3].copy()
    seeds.insert(1, "weight_seed", list(SEEDS))
    summary_rows = []
    for key in METRIC_NAMES:
        summary_rows.append({"metric": key, "mean": float(seeds[key].mean()),
                             "sample_sd": float(seeds[key].std(ddof=1)), "n_seeds": 3,
                             "interpretation": "Descriptive only: same test observations, not independent repeats"})
    return metrics_frame, cm_frame, seeds, pd.DataFrame(summary_rows)


def error_tables(root: Path, predictions: pd.DataFrame, y_true: np.ndarray):
    prob = predictions[f"mlp_probability_seed_{PRIMARY_SEED}"].to_numpy(dtype=float)
    guess = (prob >= THRESHOLD).astype(int)
    errors = []
    samples = []
    for error_type, mask in (("False Positive", (y_true == 0) & (guess == 1)),
                             ("False Negative", (y_true == 1) & (guess == 0))):
        selected = np.flatnonzero(mask)
        errors.append({"error_type": error_type, "count": int(len(selected)),
                       "test_n": len(y_true), "true_class_n": int((y_true == (0 if error_type == 'False Positive' else 1)).sum()),
                       "mean_predicted_probability": float(prob[selected].mean()) if len(selected) else np.nan})
        # Strongest confidence errors for descriptive, NOT test-time retuning.
        chosen = selected[np.argsort(-prob[selected] if error_type == 'False Positive'
                                    else prob[selected])[:5]]
        for index in chosen:
            samples.append({"original_row_index": int(predictions.iloc[index]["original_row_index"]),
                            "error_type": error_type, "true_label": int(y_true[index]),
                            "prediction": int(guess[index]), "positive_probability": float(prob[index])})
    return pd.DataFrame(errors), pd.DataFrame(samples, columns=[
        "original_row_index", "error_type", "true_label", "prediction", "positive_probability"])


def make_charts(root: Path, y_true, predictions, metrics, confusion, seeds) -> dict[str, Path]:
    out = root / "figures"
    out.mkdir(exist_ok=True)
    outputs = {}
    models = [("MLP (seed 31435)", f"mlp_probability_seed_{PRIMARY_SEED}"),
              ("Logistic Regression", "logistic_probability"),
              ("DummyClassifier", "dummy_probability")]

    # Two confusion matrices: same TN/FP/FN/TP orientation, actual rows, predicted cols.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (title, _) in zip(axes, models[:2]):
        label = "MLP seed 31435" if title.startswith("MLP") else title
        r = confusion.set_index("model").loc[label]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        ax.imshow(cm, cmap="Blues")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{value}", va="center", ha="center",
                    color="white" if value > 0.65 * cm.max() else "black", fontsize=12)
        ax.set_xticks([0, 1], labels=["No", "Yes"])
        ax.set_yticks([0, 1], labels=["No", "Yes"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(title)
    fig.suptitle("Independent test confusion matrices · threshold 0.50")
    fig.tight_layout()
    outputs["figures/test_confusion_matrices.png"] = fig

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7, label="Chance")
    for label, col in models[:2]:
        fpr, tpr, _ = roc_curve(y_true, predictions[col].to_numpy(dtype=float))
        auc = metrics.loc[metrics.model.eq("MLP seed 31435" if label.startswith("MLP") else label), "roc_auc"].iloc[0]
        ax.plot(fpr, tpr, linewidth=2, label=f"{label} · ROC-AUC {auc:.3f}")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="Independent test ROC curves", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower right")
    fig.tight_layout()
    outputs["figures/test_roc_curves.png"] = fig

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(float(np.mean(y_true)), color="gray", linestyle="--",
               label=f"Positive prevalence {np.mean(y_true):.3f}")
    for label, col in models[:2]:
        precision, recall, _ = precision_recall_curve(y_true, predictions[col].to_numpy(dtype=float))
        ap = metrics.loc[metrics.model.eq("MLP seed 31435" if label.startswith("MLP") else label), "ap"].iloc[0]
        ax.step(recall, precision, where="post", label=f"{label} · AP {ap:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Independent test precision–recall curves",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper right")
    fig.tight_layout()
    outputs["figures/test_precision_recall_curves.png"] = fig

    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.bar([str(seed) for seed in SEEDS], seeds.ap.to_numpy(dtype=float))
    ax.set(xlabel="MLP weight initialization seed", ylabel="Average Precision",
           title="Independent test AP by weight initialization seed")
    ax.set_ylim(0, max(0.1, float(seeds.ap.max() * 1.2)))
    for i, value in enumerate(seeds.ap):
        ax.text(i, value, f"{value:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    outputs["figures/test_seed_stability.png"] = fig
    return outputs


def write_report(root: Path, results: dict, figs: dict[str, object]) -> dict[str, str]:
    """Only call after the lock has been verified and metrics fully computed."""
    filename_map = {
        "test_metrics": "results/test_metrics.csv",
        "seed_stability": "results/seed_stability_results.csv",
        "seed_summary": "results/seed_stability_summary.csv",
        "bootstrap": "results/bootstrap_confidence_intervals.csv",
        "confusion": "results/test_confusion_matrices.csv",
        "errors": "results/test_error_analysis.csv",
        "error_cases": "results/test_error_cases.csv",
    }
    for key, rel in filename_map.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        results[key].to_csv(dest, index=False, float_format="%.17g")
    for rel, fig in figs.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=170, bbox_inches="tight")
        plt.close(fig)
    return {rel: file_sha(root / rel) for rel in OUTPUTS}
