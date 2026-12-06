"""Stage 4.1: no test-label access, no accidental refits/evaluations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import EXPECTED_COLUMNS
from src.final_models import (EXPECTED_SEEDS, load_frozen_selection,
                              read_dev_labels_only, read_features_without_y,
                              validate_prediction_table)


def fake_labels_csv(path):
    header = list(EXPECTED_COLUMNS)
    rows = []
    for i in range(5):
        record = {name: "1" for name in header}
        record["y"] = "yes" if i in (0, 2) else ("no" if i == 4 else "POISON_TEST_LABEL")
        rows.append(record)
    with path.open("w", encoding="utf-8") as f:
        f.write(";".join(f'"{c}"' for c in header) + "\n")
        for row in rows:
            f.write(";".join(f'"{row[c]}"' for c in header) + "\n")


def test_reads_development_labels_only(tmp_path):
    p = tmp_path / "data.csv"
    fake_labels_csv(p)
    result = read_dev_labels_only(p, [0, 2, 4])
    assert result.to_dict() == {0: 1, 2: 1, 4: 0}
    assert 1 not in result.index and 3 not in result.index


def test_dev_label_rejects_invalid_class(tmp_path):
    p = tmp_path / "data.csv"
    fake_labels_csv(p)
    with pytest.raises(ValueError, match="unexpected class"):
        read_dev_labels_only(p, [0, 1, 2, 4])


def test_label_reader_rejects_repeat_indices(tmp_path):
    p = tmp_path / "data.csv"
    fake_labels_csv(p)
    with pytest.raises(ValueError, match="not unique"):
        read_dev_labels_only(p, [0, 0, 2])


def sample_preds():
    frame = pd.DataFrame({"original_row_index": [0, 2, 7]})
    for s in EXPECTED_SEEDS:
        frame[f"mlp_probability_seed_{s}"] = [0.1, 0.9, 0.5]
        frame[f"mlp_prediction_seed_{s}"] = [0, 1, 1]
    frame["logistic_probability"] = [0.1, 0.4, 0.9]
    frame["logistic_prediction"] = [0, 0, 1]
    frame["dummy_probability"] = [0.0, 0.0, 0.0]
    frame["dummy_prediction"] = [0, 0, 0]
    return frame


def test_valid_label_free_prediction_schema():
    validate_prediction_table(sample_preds(), np.array([0, 2, 7]))


def test_prediction_schema_rejects_test_truth_column():
    frame = sample_preds()
    frame["y_true"] = [0, 1, 1]
    with pytest.raises(ValueError, match="columns"):
        validate_prediction_table(frame, np.array([0, 2, 7]))


def test_predictions_reject_wrong_holdout_indices():
    with pytest.raises(ValueError, match="row order"):
        validate_prediction_table(sample_preds(), np.array([0, 1, 7]))


def test_predictions_reject_threshold_mismatch():
    frame = sample_preds()
    frame.loc[0, "mlp_prediction_seed_31435"] = 1
    with pytest.raises(ValueError, match="threshold"):
        validate_prediction_table(frame, np.array([0, 2, 7]))


def test_predictions_reject_probability_out_of_range():
    frame = sample_preds()
    frame.loc[0, "mlp_probability_seed_31435"] = -0.5
    with pytest.raises(ValueError, match="probabilities"):
        validate_prediction_table(frame, np.array([0, 2, 7]))


def test_frozen_m5_matches_stage3_if_inputs_available():
    root = Path(__file__).resolve().parents[1]
    if not (root / "results/stage3/final_hyperparameters.json").exists():
        pytest.skip("No real Stage 3 frozen inputs")
    config, chosen = load_frozen_selection(root)
    assert config["base_seed"] == 31426
    assert chosen.id == "M5"
    assert chosen.hidden_layers == (64, 32)
