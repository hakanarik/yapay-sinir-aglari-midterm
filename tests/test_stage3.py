"""Fast Stage 3 controls; no real nested-CV scoring is performed here."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.metrics import binary_metrics, summarize_outer
from src.nested_cv import (candidate_table, make_inner_splits, make_outer_splits,
                           prepare_protocol, select_best, verify_protocol)
from src.search_space import (generate_random_candidates, save_random_candidates,
                              validate_random_candidates)
from src.training import load_training_candidates


def test_random_candidates_reproducible_and_six_budget():
    a = generate_random_candidates(31433)
    b = generate_random_candidates(31433)
    assert a == b
    assert a != generate_random_candidates(31434)
    validate_random_candidates(a)
    assert sorted(c.optimizer for c in a) == ["Adam", "Adam", "AdamW", "AdamW", "SGD+Momentum", "SGD+Momentum"]


def test_freeze_rejects_random_candidates_tampering(tmp_path):
    path = tmp_path / "random_candidates.json"
    save_random_candidates(path, 31433)
    assert save_random_candidates(path, 31433) == generate_random_candidates(31433)
    values = json.loads(path.read_text())
    values[0]["learning_rate"] = 0.99
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError):
        save_random_candidates(path, 31433)


def test_inner_outer_stratified_and_disjoint():
    y = pd.Series(([0] * 180) + ([1] * 30))
    outer = make_outer_splits(y, 31431)
    assert len(outer) == 3
    assert all(not set(train).intersection(val) for train, val in outer)
    assert all(len(train) + len(val) == len(y) for train, val in outer)
    assert outer[0][0].tolist() == make_outer_splits(y, 31431)[0][0].tolist()
    for tr, _ in outer:
        inner = make_inner_splits(y.iloc[tr], 32432)
        assert len(inner) == 3
        assert all(set(t).isdisjoint(set(v)) for t, v in inner)


def test_selection_only_inner_ap_and_stable_tie():
    candidates = load_training_candidates("configs/manual_candidates.json")
    values = []
    for c in candidates:
        for fold in range(1, 4):
            values.append({"candidate_id": c.id, "inner_fold": fold,
                           "ap": 0.4 if c.id in {"M1", "M2"} else 0.2,
                           "train_seconds": 0.1, "best_epoch": 2})
    selected = select_best(values, candidates)
    assert selected["winner"] == "M1"   # AP tie resolved by fixed ID
    assert selected["summary"].shape[0] == 6
    with pytest.raises(ValueError):
        select_best(values[:-1], candidates)  # missing M6 fold


def test_metrics_ap_and_sample_sd():
    values = binary_metrics([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.8])
    assert values["ap"] == pytest.approx(1.0)
    assert values["sensitivity"] == pytest.approx(1.0)
    rows = []
    for fold, ap in enumerate([0.3, 0.4, 0.5], 1):
        rows.append({"method": "manual", "outer_fold": fold, "train_seconds": 1.0,
                     **{name: ap for name in values}})
    summary = summarize_outer(pd.DataFrame(rows))
    assert summary.loc[0, "ap_mean"] == pytest.approx(0.4)
    assert summary.loc[0, "ap_sd"] == pytest.approx(0.1)


def test_no_test_metric_used_to_choose_candidate():
    # Select-best takes only candidate ID + fold-local AP and has no outer / test inputs.
    assert "outer_ap" not in select_best.__code__.co_varnames
    assert "test_ap" not in select_best.__code__.co_varnames


def test_protocol_lock_detects_modified_files(tmp_path):
    import shutil
    for dirname in ("configs", "src", "results"):
        (tmp_path / dirname).mkdir()
    from src.nested_cv import INPUT_FILES
    for rel in INPUT_FILES:
        source = Path(rel)
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.exists():
            shutil.copyfile(source, target)
    prepare_protocol(tmp_path)
    verify_protocol(tmp_path)
    with (tmp_path / "configs/manual_candidates.json").open("a") as out:
        out.write("\n")
    with pytest.raises(RuntimeError, match="changed"):
        verify_protocol(tmp_path)


def test_manual_and_random_candidates_form_12_fixed_rows():
    table = candidate_table(".")
    assert len(table) == 12
    assert (table.method == "manual").sum() == 6
    assert (table.method == "random").sum() == 6
