"""Stage 4.2 tests: metric math, frozen threshold, CI, lock-first label access."""
from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.data import EXPECTED_COLUMNS
from src.final_evaluation import (
    BOOTSTRAP_SEED, SEEDS, bootstrap_percentile_ci, evaluate_tables,
    read_test_labels_only, error_tables,
)
from src import stage4_evaluation_cli as cli


def fake_predictions(n=10):
    data = {"original_row_index": list(range(n))}
    p = np.array([.02, .1, .8, .7, .35, .6, .4, .92, .2, .77][:n])
    for seed in SEEDS:
        data[f"mlp_probability_seed_{seed}"] = p
        data[f"mlp_prediction_seed_{seed}"] = (p >= .5).astype(int)
    for name in ["logistic", "dummy"]:
        data[f"{name}_probability"] = p if name == "logistic" else np.zeros(n)
        data[f"{name}_prediction"] = (data[f"{name}_probability"] >= .5).astype(int)
    return pd.DataFrame(data)


def test_primary_metrics_match_sklearn_and_threshold():
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1, 0, 1])
    preds = fake_predictions()
    table, conf, seeds, summaries = evaluate_tables(preds, y)
    primary = table.iloc[0]
    p = preds.mlp_probability_seed_31435.to_numpy()
    assert primary.model == "MLP seed 31435"
    assert primary.primary
    assert primary.ap == pytest.approx(average_precision_score(y, p))
    assert primary.roc_auc == pytest.approx(roc_auc_score(y, p))
    assert conf.iloc[0][["tn", "fp", "fn", "tp"]].tolist() == confusion_matrix(y, p >= 0.5).ravel().tolist()
    assert len(seeds) == 3
    assert (summaries.n_seeds == 3).all()


def test_seed_sd_is_sample_sd_not_confidence_interval():
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1, 0, 1])
    preds = fake_predictions()
    preds["mlp_probability_seed_31436"] = np.array([.1, .9, .2, .1, .9, .1, .8, .7, .1, .9])
    preds["mlp_probability_seed_31437"] = np.array([.1, .2, .9, .1, .95, .1, .7, .75, .1, .8])
    _, _, seeds, summaries = evaluate_tables(preds, y)
    ap = summaries.set_index("metric").loc["ap"]
    assert ap.sample_sd == pytest.approx(np.std(seeds.ap.to_numpy(), ddof=1))


def test_bootstrap_2000_reproducible_and_bounded():
    y = np.tile([0, 0, 1, 0, 1], 20)
    p = np.linspace(.05, .95, len(y))
    a = bootstrap_percentile_ci(y, p, repetitions=1000, seed=BOOTSTRAP_SEED)
    b = bootstrap_percentile_ci(y, p, repetitions=1000, seed=BOOTSTRAP_SEED)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.metric) == {"ap", "roc_auc", "f1"}
    assert (a.ci_95_lower <= a.ci_95_upper).all()
    assert (a.bootstrap_valid_repetitions == 1000).all()
    assert (a.bootstrap_attempts >= 1000).all()


def test_bootstrap_rejects_inadequate_repetition_budget():
    with pytest.raises(ValueError, match="1,000"):
        bootstrap_percentile_ci(np.array([0, 1]), np.array([.3, .7]), repetitions=999)


def test_test_label_reader_preserves_frozen_row_order(tmp_path):
    path = tmp_path / "bank-additional.csv"
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(EXPECTED_COLUMNS)
        for i in range(4119):
            row = ["0"] * len(EXPECTED_COLUMNS)
            row[-1] = "yes" if i % 7 == 0 else "no"
            writer.writerow(row)
    test_rows = np.arange(0, 824)
    labels = read_test_labels_only(path, test_rows[::-1])
    assert labels[0] == int(test_rows[-1] % 7 == 0)
    assert labels[-1] == 1
    assert labels.sum() == sum(i % 7 == 0 for i in test_rows)


def test_evaluation_must_verify_git_lock_before_reading_labels(tmp_path):
    with patch.object(cli, "assert_evaluation_gate", side_effect=RuntimeError("NO LOCK")) as gate, \
         patch.object(cli, "read_test_labels_only") as labels:
        with pytest.raises(RuntimeError, match="NO LOCK"):
            cli.evaluate(tmp_path)
        gate.assert_called_once()
        labels.assert_not_called()


def test_lock_detection_does_not_accept_missing_git(tmp_path):
    with pytest.raises(RuntimeError):
        cli.git_lock_commit(tmp_path)


def test_error_counts_are_correct(tmp_path):
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1, 0, 1])
    preds = fake_predictions()
    errors, examples = error_tables(tmp_path, preds, y)
    p = preds.mlp_probability_seed_31435.to_numpy()
    assert errors.set_index("error_type").loc["False Positive", "count"] == int(((p >= .5) & (y == 0)).sum())
    assert errors.set_index("error_type").loc["False Negative", "count"] == int(((p < .5) & (y == 1)).sum())
    assert set(examples.error_type).issubset({"False Positive", "False Negative"})
