"""Stage 4.1: produce label-blind, reproducible holdout predictions.

No test metrics and no test-label loading exist in this module. The independent
holdout is used only AFTER model selection; its features are only transformed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.data import (CATEGORICAL_FEATURES, EXPECTED_COLUMNS, LABEL_MAP,
                      NUMERIC_FEATURES, load_config)
from src.nested_cv import sha256, verify_protocol
from src.preprocessing import PreprocessingOptions, build_preprocessor, validate_features
from src.training import (load_training_candidates, predict_proba, train_mlp)

FEATURES = tuple(n for n in EXPECTED_COLUMNS if n not in ("duration", "y"))
EXPECTED_SEEDS = (31435, 31436, 31437)
PREDICTION_PATH = Path("results/test_predictions_locked.csv")
ARTIFACT_DIR = Path("results/stage4")


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_dev_labels_only(csv_path: Path, dev_indices) -> pd.Series:
    """Only access y cells on development row indices; never index test-row y.

    Note: the public source file physically contains both groups; this code
    deliberately never materializes, indexes or uses independent test y.
    """
    wanted = set(map(int, dev_indices))
    if len(wanted) != len(dev_indices):
        raise ValueError("Development indices are not unique")
    labels = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        if tuple(header) != EXPECTED_COLUMNS:
            raise ValueError("Dataset column order differs from frozen UCI schema")
        y_col = header.index("y")
        for row_index, row in enumerate(reader):
            if row_index in wanted:  # NEVER access y on independent test rows
                label = row[y_col]
                if label not in LABEL_MAP:
                    raise ValueError("Development y contains unexpected class")
                labels[row_index] = LABEL_MAP[label]
    if set(labels) != wanted:
        raise ValueError("Missing development labels")
    return pd.Series(labels, dtype="int8").sort_index()


def read_features_without_y(csv_path: Path) -> pd.DataFrame:
    """Read only the 19 allowed inputs, excluding both y and duration."""
    raw = pd.read_csv(csv_path, sep=";", usecols=list(FEATURES), encoding="utf-8")
    if raw.shape != (4119, 19) or set(raw.columns) != set(FEATURES):
        raise ValueError("Unexpected UCI feature schema")
    validate_features(raw)
    return raw


def split_indices(split_path: Path) -> tuple[np.ndarray, np.ndarray]:
    split = pd.read_csv(split_path)
    if list(split.columns) != ["original_row_index", "split"]:
        raise ValueError("Unexpected split CSV columns")
    if split["original_row_index"].tolist() != list(range(4119)):
        raise ValueError("Original indexes must be exactly 0..4118")
    if set(split["split"]) != {"development", "test"}:
        raise ValueError("Split must have development and test only")
    dev_idx = split.loc[split.split.eq("development"), "original_row_index"].to_numpy(dtype=int)
    test_idx = split.loc[split.split.eq("test"), "original_row_index"].to_numpy(dtype=int)
    if len(dev_idx) != 3295 or len(test_idx) != 824 or len(set(dev_idx) & set(test_idx)):
        raise ValueError("Independent test split is invalid")
    return dev_idx, test_idx


def validate_prediction_table(frame: pd.DataFrame, test_indices: np.ndarray, seeds=EXPECTED_SEEDS) -> None:
    columns = ["original_row_index"]
    for seed in seeds:
        columns += [f"mlp_probability_seed_{seed}", f"mlp_prediction_seed_{seed}"]
    columns += ["logistic_probability", "logistic_prediction", "dummy_probability", "dummy_prediction"]
    if list(frame.columns) != columns:
        raise ValueError("Unexpected prediction columns or target/label leakage")
    if frame.original_row_index.tolist() != list(map(int, test_indices)):
        raise ValueError("Predictions row order does not match independent test")
    for col in columns[1:]:
        if "probability" in col:
            x = frame[col].to_numpy(dtype=float)
            if not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
                raise ValueError("Invalid predicted probabilities")
        else:
            if not set(frame[col].unique()).issubset({0, 1}):
                raise ValueError("Invalid predicted class")
    for seed in seeds:
        p = frame[f"mlp_probability_seed_{seed}"].to_numpy(dtype=float)
        c = frame[f"mlp_prediction_seed_{seed}"].to_numpy(dtype=int)
        if not np.array_equal((p >= 0.5).astype(int), c):
            raise ValueError("MLP threshold inconsistency")
    for prefix in ("logistic", "dummy"):
        p = frame[f"{prefix}_probability"].to_numpy(dtype=float)
        c = frame[f"{prefix}_prediction"].to_numpy(dtype=int)
        if not np.array_equal((p >= 0.5).astype(int), c):
            raise ValueError("Reference threshold inconsistency")


def load_frozen_selection(root: Path) -> tuple[dict, object]:
    frozen = json.loads((root / "results/stage3/final_hyperparameters.json").read_text(encoding="utf-8"))
    config = load_config(root / "configs/experiment.json")
    if frozen["base_seed"] != config["base_seed"] or frozen["selected_candidate"] != "M5":
        raise RuntimeError("Unexpected frozen Stage 3 selection; do not silently switch models")
    if frozen["selected_method"] != "manual" or frozen["threshold"] != 0.5:
        raise RuntimeError("Frozen method/threshold differs")
    candidates = load_training_candidates(root / "configs/manual_candidates.json")
    chosen = next(c for c in candidates if c.id == frozen["selected_candidate"])
    recorded = {**asdict(chosen), "hidden_layers": list(chosen.hidden_layers)}
    if recorded != frozen["candidate_config"]:
        raise RuntimeError("Selected candidate does not match frozen M5 candidate file")
    _, stage3_lock = verify_protocol(root)
    digest = hashlib.sha256(json.dumps(stage3_lock["input_sha256"], sort_keys=True).encode()).hexdigest()
    if digest != frozen["protocol_sha"]:
        raise RuntimeError("Stage 3 results are inconsistent with locked protocol")
    return config, chosen


def expected_input_hashes(root: Path) -> dict[str, str]:
    files = (
        "configs/experiment.json", "configs/manual_candidates.json",
        "configs/random_candidates.json", "results/dataset_split.csv",
        "results/split_manifest.json", "results/stage3/protocol_lock.json",
        "results/stage3/final_hyperparameters.json", "src/final_models.py",
        "src/stage4_cli.py", "src/training.py", "src/mlp.py", "src/preprocessing.py",
        "src/reference_models.py", "src/data.py", "src/nested_cv.py",
    )
    if any(not (root / name).is_file() for name in files):
        raise FileNotFoundError("Stage 4.1 source or frozen input missing")
    return {name: sha256(root / name) for name in files}


def make_plan(root: Path, git_sha: str) -> dict:
    config, chosen = load_frozen_selection(root)
    manifest = json.loads((root / "results/split_manifest.json").read_text(encoding="utf-8"))
    raw = root / "data/bank-additional.csv"
    if not raw.exists() or sha256(raw) != manifest["raw_csv_sha256"]:
        raise RuntimeError("Raw UCI CSV missing or different from the frozen Stage 1 dataset")
    if sha256(root / "results/dataset_split.csv") != manifest["split_csv_sha256"]:
        raise RuntimeError("Dataset split changed after Stage 1")
    plan = {
        "phase": "Stage 4.1 — label-blind prediction lock",
        "source_git_commit": git_sha,
        "base_seed": config["base_seed"],
        "selected_candidate": chosen.id,
        "weight_seeds": list(config["seeds"]["final_model_seeds"]),
        "monitor_seed": config["seeds"]["early_stop"],
        "data_order_seed": config["seeds"]["pytorch"],
        "threshold": 0.5,
        "independent_test_labels": "NEVER ACCESSED / NO TEST METRICS",
        "input_sha256": expected_input_hashes(root),
        "raw_csv_sha256": manifest["raw_csv_sha256"],
    }
    if tuple(plan["weight_seeds"]) != EXPECTED_SEEDS:
        raise RuntimeError("Unexpected seed list")
    return plan


def verify_plan(root: Path, current_commit: str | None = None) -> dict:
    path = root / ARTIFACT_DIR / "phase1_plan.json"
    if not path.exists():
        raise FileNotFoundError("Run stage4_cli prepare first")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan["input_sha256"] != expected_input_hashes(root):
        raise RuntimeError("Locked source or configuration changed after prepare")
    if current_commit is not None and current_commit != plan["source_git_commit"]:
        raise RuntimeError("Source commit moved after preparing Stage 4.1; stop and inspect")
    config, _ = load_frozen_selection(root)
    if list(config["seeds"]["final_model_seeds"]) != plan["weight_seeds"]:
        raise RuntimeError("Seed policy differs")
    return plan


def fit_and_predict(root: Path, current_commit: str) -> dict:
    """Only writes models, metadata and label-free predictions. NO scoring."""
    root = root.resolve()
    plan = verify_plan(root, current_commit)
    out = root / ARTIFACT_DIR
    predictions_path = root / PREDICTION_PATH
    manifest_path = out / "phase1_lock_manifest.json"
    if predictions_path.exists() or manifest_path.exists():
        raise RuntimeError("Predictions already exist: never overwrite a potential test lock")
    config, chosen = load_frozen_selection(root)
    raw_path = root / "data/bank-additional.csv"
    if sha256(raw_path) != plan["raw_csv_sha256"]:
        raise RuntimeError("Dataset changed after Stage 4.1 prepare")
    dev_idx, test_idx = split_indices(root / "results/dataset_split.csv")
    X = read_features_without_y(raw_path)
    y_dev = read_dev_labels_only(raw_path, dev_idx)
    X_dev, X_test = X.iloc[dev_idx], X.iloc[test_idx]
    y_dev = y_dev.loc[dev_idx]
    assert set(y_dev.unique()) == {0, 1}
    # The independent test has only X; no y_test variable is ever constructed.
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)   # Same execution policy as Stage 3
    frame = pd.DataFrame({"original_row_index": test_idx})
    records = []
    protected_paths = []
    try:
        for weight_seed in plan["weight_seeds"]:
            log_path = out / f"mlp_seed_{weight_seed}_history.csv"
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                trained = train_mlp(
                    X_dev, y_dev, chosen,
                    monitor_seed=plan["monitor_seed"],
                    weight_seed=weight_seed,
                    data_order_seed=plan["data_order_seed"],
                    max_epochs=config["training"]["maximum_epochs"],
                    early_stopping_patience=config["training"]["early_stopping"]["patience"],
                    scheduler_patience=config["training"]["scheduler"]["patience"],
                    scheduler_factor=config["training"]["scheduler"]["factor"],
                    scheduler_min_lr=config["training"]["scheduler"]["min_lr"],
                    clip_lower=config["preprocessing"]["clipping"]["lower_quantile"],
                    clip_upper=config["preprocessing"]["clipping"]["upper_quantile"],
                    device="cpu", log_path=log_path,
                )
            probs = predict_proba(trained, X_test)
            frame[f"mlp_probability_seed_{weight_seed}"] = probs
            frame[f"mlp_prediction_seed_{weight_seed}"] = (probs >= 0.5).astype(int)
            model_path = model_dir / f"mlp_seed_{weight_seed}_state.pt"
            preproc_path = model_dir / f"mlp_seed_{weight_seed}_preprocessor.joblib"
            torch.save(trained.model.cpu().state_dict(), model_path)
            joblib.dump(trained.preprocessor, preproc_path)
            protected_paths += [log_path, model_path, preproc_path]
            records.append({
                "weight_seed": weight_seed,
                "monitor_seed": plan["monitor_seed"],
                "data_order_seed": plan["data_order_seed"],
                "fit_n": len(trained.fit_positions),
                "monitor_n": len(trained.monitor_positions),
                "input_dim": trained.input_dim,
                "parameter_count": trained.parameter_count,
                "best_epoch": trained.best_epoch,
                "stopped_epoch": trained.stopped_epoch,
                "best_monitor_bce": trained.best_monitor_loss,
                "restored_monitor_bce": trained.restored_monitor_loss,
                "stopped_early": trained.stopped_early,
                "train_seconds": trained.train_seconds,
                "warnings": [str(w.message) for w in captured],
                "model_state": str(model_path.relative_to(root)),
                "preprocessor": str(preproc_path.relative_to(root)),
                "history": str(log_path.relative_to(root)),
            })
        # Reference model training: development ONLY, same fixed preprocessing as Stage 3.
        references = [
            ("logistic", LogisticRegression(max_iter=2000, random_state=31426)),
            ("dummy", DummyClassifier(strategy="most_frequent")),
        ]
        reference_records = {}
        for name, estimator in references:
            pipe = make_pipeline(build_preprocessor(PreprocessingOptions(scaler="StandardScaler")), estimator)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipe.fit(X_dev, y_dev)
            prob = pipe.predict_proba(X_test)[:, 1]
            frame[f"{name}_probability"] = prob
            frame[f"{name}_prediction"] = (prob >= 0.5).astype(int)
            model_path = model_dir / f"{name}_pipeline.joblib"
            joblib.dump(pipe, model_path)
            protected_paths.append(model_path)
            reference_records[name] = {"path": str(model_path.relative_to(root)),
                                       "warnings": [str(w.message) for w in caught]}
        validate_prediction_table(frame, test_idx)
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(predictions_path, index=False, float_format="%.17g")
        protected_paths.append(predictions_path)
        # Verify saved CSV did not introduce precision or row order problems.
        validate_prediction_table(pd.read_csv(predictions_path), test_idx)
        manifest = {
            "phase": "Stage 4.1 — label-blind LOCK CANDIDATE, awaiting dedicated Git commit",
            "source_git_commit": plan["source_git_commit"],
            "selected_candidate": chosen.id,
            "threshold": 0.5,
            "development_n": len(dev_idx),
            "test_n": len(test_idx),
            "primary_seed": EXPECTED_SEEDS[0],
            "seeds": records,
            "reference_models": reference_records,
            "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                            "pandas": pd.__version__, "sklearn": sklearn.__version__,
                            "torch": torch.__version__, "device": "cpu", "cpu_threads": 1},
            "prediction_path": str(PREDICTION_PATH),
            "file_sha256": {str(p.relative_to(root)): sha256(p) for p in protected_paths},
            "test_label_policy": "No label access on test rows; no scoring, AP, ROC, F1 or thresholds optimized",
        }
        atomic_json(manifest_path, manifest)
        return {"status": "PREDICTIONS CREATED — NOT YET GIT LOCKED",
                "source_commit": plan["source_git_commit"],
                "selected_candidate": chosen.id,
                "seed_count": len(records), "test_n": len(test_idx),
                "prediction_file": str(PREDICTION_PATH), "files_to_lock": len(protected_paths) + 2}
    except Exception:
        # Leave evidence for diagnosis; do not silently overwrite after a failure.
        raise


def verify_outputs(root: Path) -> dict:
    plan = verify_plan(root)
    manifest_path = root / ARTIFACT_DIR / "phase1_lock_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Stage 4.1 fit has not finished")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected in manifest["file_sha256"].items():
        if not (root / rel).is_file() or sha256(root / rel) != expected:
            raise RuntimeError(f"Locked artifact changed or missing: {rel}")
    dev_idx, test_idx = split_indices(root / "results/dataset_split.csv")
    predictions = pd.read_csv(root / PREDICTION_PATH)
    validate_prediction_table(predictions, test_idx, seeds=tuple(plan["weight_seeds"]))
    if manifest["source_git_commit"] != plan["source_git_commit"]:
        raise RuntimeError("Model provenance differs from source commit")
    if len(manifest["seeds"]) != 3 or [r["weight_seed"] for r in manifest["seeds"]] != plan["weight_seeds"]:
        raise RuntimeError("Unexpected model seed records")
    if (manifest["development_n"], manifest["test_n"]) != (len(dev_idx), len(test_idx)):
        raise RuntimeError("Wrong data split sizes")
    return {"status": "LABEL-BLIND PREDICTION ARTIFACTS VERIFIED",
            "source_git_commit": plan["source_git_commit"],
            "independent_test_n": len(test_idx),
            "artifacts_verified": len(manifest["file_sha256"]),
            "test_metrics_computed": False}
