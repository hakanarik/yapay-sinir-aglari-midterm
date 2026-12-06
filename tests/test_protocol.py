"""Sentetik verilerle protokol testleri. Sentetik değerler ASLA rapor verisi değildir."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.data import (
    CATEGORICAL_FEATURES,
    EXPECTED_COLUMNS,
    NUMERIC_FEATURES,
    create_or_load_split,
    duplicate_audit,
    get_development_data,
    load_config,
    load_raw_dataset,
)


def synthetic_dataset() -> pd.DataFrame:
    """Yalnızca otomatik unit test için veri; gerçek UCI verisi yerine kullanılamaz."""
    n = 4119
    df = pd.DataFrame(index=range(n))
    for col in NUMERIC_FEATURES:
        df[col] = np.arange(n, dtype=float) + 1.0
    for col in CATEGORICAL_FEATURES:
        df[col] = np.where(np.arange(n) % 3 == 0, "unknown", "known")
    df["duration"] = np.arange(n, dtype=float) + 50
    df["y"] = np.where(np.arange(n) % 9 == 0, "yes", "no")
    return df[list(EXPECTED_COLUMNS)]


@pytest.fixture
def setup_data(tmp_path):
    csv = tmp_path / "bank-additional.csv"
    synthetic_dataset().to_csv(csv, sep=";", index=False)
    cfg = load_config("configs/experiment.json")
    df = load_raw_dataset(csv, download=False)
    return csv, cfg, df, tmp_path / "results"


def test_seed_correct():
    cfg = load_config("configs/experiment.json")
    assert cfg["base_seed"] == 29400 + 2026
    assert cfg["seeds"]["split"] == 31430


def test_schema_and_duration_removed(setup_data):
    csv, cfg, raw, out = setup_data
    split, manifest = create_or_load_split(raw, out, cfg, csv)
    dev = get_development_data(raw, split, manifest)
    assert raw.shape == (4119, 21)
    assert dev.X.shape == (3295, 19)
    assert len(dev.y) == 3295
    assert "duration" not in dev.X.columns
    assert "y" not in dev.X.columns


def test_split_reproducible_and_no_label_leakage(setup_data):
    csv, cfg, raw, out = setup_data
    split1, manifest1 = create_or_load_split(raw, out, cfg, csv)
    split2, manifest2 = create_or_load_split(raw, out, cfg, csv)
    pd.testing.assert_frame_equal(split1, split2)
    assert manifest1 == manifest2
    assert split1["split"].value_counts().to_dict() == {"development": 3295, "test": 824}
    assert list(split1.columns) == ["original_row_index", "split"]
    assert "y" not in (out / "dataset_split.csv").read_text(encoding="utf-8").splitlines()[0]
    assert (out / "split_summary.csv").exists()
    assert (out / "split_manifest.json").exists()
    assert len(set(split1.original_row_index)) == 4119


def test_stratification(setup_data):
    csv, cfg, raw, out = setup_data
    split, _ = create_or_load_split(raw, out, cfg, csv)
    positive = raw.y.eq("yes")
    overall = positive.mean()
    dev_rate = positive.loc[split.loc[split["split"].eq("development"), "original_row_index"]].mean()
    test_rate = positive.loc[split.loc[split["split"].eq("test"), "original_row_index"]].mean()
    assert abs(overall - dev_rate) < 0.005
    assert abs(overall - test_rate) < 0.005


def test_split_tampering_is_detected(setup_data):
    csv, cfg, raw, out = setup_data
    create_or_load_split(raw, out, cfg, csv)
    p = out / "dataset_split.csv"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="değiştirilmiş"):
        create_or_load_split(raw, out, cfg, csv)


def test_exact_duplicates_block_new_split(setup_data):
    csv, cfg, raw, out = setup_data
    raw.loc[1] = raw.loc[0]
    assert duplicate_audit(raw)["exact_duplicate_extra_rows"] == 1
    with pytest.raises(RuntimeError, match="tamamen aynı"):
        create_or_load_split(raw, out, cfg, csv)


def test_local_file_wrong_dataset_rejected(tmp_path):
    csv = tmp_path / "bank-additional.csv"
    synthetic_dataset().iloc[:100].to_csv(csv, sep=";", index=False)
    with pytest.raises(ValueError, match="Yanlış dataset"):
        load_raw_dataset(csv, download=False)
