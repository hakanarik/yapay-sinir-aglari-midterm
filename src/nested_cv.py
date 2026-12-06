"""Stage 3: rigorous 3x3 nested CV on DEVELOPMENT ONLY.

Methods are selected on inner AP. Outer evaluation is used only once per
selected method per fold, never to change candidates or thresholds.
Full-development 3-fold inner CV separately determines the final configuration.
All trials are checkpointed so interrupted experiments can resume safely.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from src.data import (
    create_or_load_split, get_development_data, load_config, load_raw_dataset,
)
from src.metrics import binary_metrics, summarize_outer
from src.reference_models import evaluate_references
from src.search_space import save_random_candidates, validate_random_candidates
from src.training import load_training_candidates, predict_proba, train_mlp

SOURCE_FILES = (
    "src/data.py", "src/preprocessing.py", "src/mlp.py", "src/training.py",
    "src/metrics.py", "src/reference_models.py", "src/search_space.py",
    "src/nested_cv.py", "src/stage3_cli.py",
)
INPUT_FILES = (
    "configs/experiment.json", "configs/manual_candidates.json",
    "configs/random_candidates.json", "results/dataset_split.csv",
    "results/split_manifest.json", *SOURCE_FILES,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_fingerprints(root: Path) -> dict[str, str]:
    missing = [name for name in INPUT_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Stage 3 input files are missing: {missing}")
    return {name: sha256(root / name) for name in INPUT_FILES}


def _write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def prepare_protocol(root: str | Path) -> dict:
    """Create R1--R6 once; lock all code/config/split file SHA-256 hashes."""
    root = Path(root).resolve()
    config = load_config(root / "configs/experiment.json")
    manual = load_training_candidates(root / "configs/manual_candidates.json")
    if [x.id for x in manual] != [f"M{i}" for i in range(1, 7)]:
        raise ValueError("Expected M1--M6 in the frozen manual file")
    random_cs = save_random_candidates(
        root / "configs/random_candidates.json", config["seeds"]["random_search"]
    )
    validate_random_candidates(random_cs)
    if len(manual) != 6 or len(random_cs) != 6:
        raise ValueError("Equal search budget of six candidates per method is mandatory")
    input_hashes = input_fingerprints(root)
    stamp = {
        "protocol": "Stage 3: 3 outer, 3 inner, 6 manual + 6 random candidates",
        "base_seed": config["base_seed"],
        "seeds": config["seeds"],
        "outer_folds": config["protocol"]["outer_folds"],
        "inner_folds": config["protocol"]["inner_folds"],
        "max_epochs": config["protocol"]["max_epochs"],
        "metric": "average_precision_score",
        "test_policy": "Never use independent test labels or features in Stage 3",
        "tie_policy": "Higher mean AP; ties by candidate ID; between searches Manual wins exact ties",
        "input_sha256": input_hashes,
    }
    if (stamp["outer_folds"], stamp["inner_folds"], stamp["max_epochs"]) != (3, 3, 150):
        raise ValueError("3x3 nested CV and max 150 epochs are compulsory")
    lock = root / "results/stage3/protocol_lock.json"
    if lock.exists():
        recorded = json.loads(lock.read_text(encoding="utf-8"))
        if recorded != stamp:
            raise RuntimeError("Frozen protocol/input SHA changed. Never mix old results with changed code or settings.")
    else:
        _write_json_atomic(lock, stamp)
    return stamp


def verify_protocol(root: str | Path) -> tuple[dict, dict]:
    root = Path(root).resolve()
    config = load_config(root / "configs/experiment.json")
    lock = root / "results/stage3/protocol_lock.json"
    if not lock.exists():
        raise FileNotFoundError("First run: python -m src.stage3_cli prepare")
    recorded = json.loads(lock.read_text(encoding="utf-8"))
    actual = input_fingerprints(root)
    if actual != recorded["input_sha256"]:
        changed = [k for k, v in actual.items() if recorded["input_sha256"].get(k) != v]
        raise RuntimeError(f"Experiment protocol changed after freeze: {changed}. Stop, review and create a new experiment.")
    return config, recorded


def candidate_table(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    manual = load_training_candidates(root / "configs/manual_candidates.json")
    random_cs = load_training_candidates(root / "configs/random_candidates.json")
    validate_random_candidates(random_cs)
    return pd.DataFrame([{"method": method, **asdict(c)}
                         for method, cs in (("manual", manual), ("random", random_cs)) for c in cs])


def make_outer_splits(y: pd.Series | np.ndarray, seed: int):
    values = np.asarray(y, dtype=int)
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    return list(splitter.split(np.zeros(len(values)), values))


def make_inner_splits(y_train: pd.Series | np.ndarray, seed: int):
    values = np.asarray(y_train, dtype=int)
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    return list(splitter.split(np.zeros(len(values)), values))


def select_best(candidate_rows: list[dict], candidates: list) -> dict:
    """Select one candidate by mean AP only, deterministic ID tie break."""
    frame = pd.DataFrame(candidate_rows)
    if frame.empty or not {"candidate_id", "inner_fold", "ap"}.issubset(frame.columns):
        raise ValueError("Incomplete inner validation results")
    counts = frame.groupby("candidate_id")["inner_fold"].nunique()
    if set(counts.index) != {c.id for c in candidates} or not counts.eq(3).all():
        raise ValueError("Every candidate needs exactly 3 inner validation folds")
    summary = (frame.groupby("candidate_id", as_index=False)
               .agg(ap_mean=("ap", "mean"), ap_sd=("ap", "std"),
                    train_seconds_sum=("train_seconds", "sum"),
                    best_epoch_mean=("best_epoch", "mean")))
    summary = summary.sort_values(["ap_mean", "candidate_id"], ascending=[False, True]).reset_index(drop=True)
    best = summary.iloc[0]
    return {"winner": str(best["candidate_id"]), "mean_ap": float(best["ap_mean"]),
            "summary": summary}


def _record_trial(
    root: Path, folder: str, ident: str, X_train: pd.DataFrame, y_train: pd.Series,
    X_eval: pd.DataFrame, y_eval: pd.Series, candidate, *,
    monitor_seed: int, weight_seed: int, shuffle_seed: int,
    config: dict, protocol_sha: str,
) -> dict:
    base = root / "results/stage3/trials" / folder
    dest = base / f"{ident}.json"
    history = base / f"{ident}_history.csv"
    if dest.exists():
        if not history.exists():
            raise RuntimeError(f"Cached trial is missing epoch history: {history}")
        record = json.loads(dest.read_text(encoding="utf-8"))
        if record.get("protocol_sha") != protocol_sha or record.get("candidate_id") != candidate.id:
            raise RuntimeError(f"Stale trial cache: {dest}")
        return record
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            fit = train_mlp(
                X_train, y_train, candidate,
                monitor_seed=monitor_seed, weight_seed=weight_seed,
                data_order_seed=shuffle_seed,
                max_epochs=config["training"]["maximum_epochs"],
                early_stopping_patience=config["training"]["early_stopping"]["patience"],
                scheduler_patience=config["training"]["scheduler"]["patience"],
                scheduler_factor=config["training"]["scheduler"]["factor"],
                scheduler_min_lr=config["training"]["scheduler"]["min_lr"],
                clip_lower=config["preprocessing"]["clipping"]["lower_quantile"],
                clip_upper=config["preprocessing"]["clipping"]["upper_quantile"],
                device="cpu", log_path=history,
            )
    except Exception as exc:
        # Preserve failed/unstable training evidence; never silently discard failures.
        _write_json_atomic(base / f"{ident}_failure.json", {
            "protocol_sha": protocol_sha,
            "candidate_id": candidate.id,
            "failure_type": type(exc).__name__,
            "failure_message": str(exc),
            "monitor_seed": int(monitor_seed),
            "weight_seed": int(weight_seed),
            "shuffle_seed": int(shuffle_seed),
        })
        raise
    metrics = binary_metrics(np.asarray(y_eval), predict_proba(fit, X_eval), threshold=0.5)
    record = {
        "protocol_sha": protocol_sha, "candidate_id": candidate.id,
        **metrics,
        "best_epoch": int(fit.best_epoch), "stopped_epoch": int(fit.stopped_epoch),
        "best_monitor_bce": float(fit.best_monitor_loss),
        "restored_monitor_bce": float(fit.restored_monitor_loss),
        "train_seconds": float(fit.train_seconds),
        "parameter_count": int(fit.parameter_count),
        "input_dim": int(fit.input_dim),
        "stopped_early": bool(fit.stopped_early),
        "monitor_seed": int(monitor_seed), "weight_seed": int(weight_seed),
        "shuffle_seed": int(shuffle_seed),
        "fit_count": int(len(fit.fit_positions)),
        "monitor_count": int(len(fit.monitor_positions)),
        "warnings": " | ".join(str(w.message) for w in captured),
        "history_file": str(history.relative_to(root)),
    }
    _write_json_atomic(dest, record)
    return record


def _run_inner_search(
    root: Path, X: pd.DataFrame, y: pd.Series, candidates: list,
    method: str, folder: str, inner_seed: int, seed_offset: int,
    config: dict, protocol_sha: str,
) -> tuple[list[dict], pd.DataFrame, dict]:
    rows = []
    # SAME exact inner splits and training seeds across manual and random search.
    folds = make_inner_splits(y, seed=inner_seed)
    for inner_num, (train_pos, val_pos) in enumerate(folds, 1):
        X_train, y_train = X.iloc[train_pos], y.iloc[train_pos]
        X_val, y_val = X.iloc[val_pos], y.iloc[val_pos]
        assert set(train_pos).isdisjoint(set(val_pos))
        for c in candidates:
            record = _record_trial(
                root, folder, f"{c.id}_inner_{inner_num}",
                X_train, y_train, X_val, y_val, c,
                monitor_seed=config["seeds"]["early_stop"] + seed_offset + inner_num,
                weight_seed=config["seeds"]["pytorch"] + seed_offset + inner_num,
                shuffle_seed=config["seeds"]["pytorch"] + seed_offset + inner_num,
                config=config, protocol_sha=protocol_sha,
            )
            rows.append({"method": method, "stage": folder, "candidate_id": c.id,
                         "inner_fold": inner_num, "inner_train_n": len(train_pos),
                         "inner_validation_n": len(val_pos), **record})
    chosen = select_best(rows, candidates)
    return rows, chosen["summary"], chosen


def _load_development(root: Path, config: dict):
    raw_path = root / "data/bank-additional.csv"
    raw = load_raw_dataset(raw_path, download=False)
    split, manifest = create_or_load_split(raw, root / "results", config, raw_path)
    dev = get_development_data(raw, split, manifest)
    if len(dev.y) != 3295 or len(dev.X.columns) != 19:
        raise RuntimeError("Unexpected development dataset")
    return dev


def run_smoke(root: str | Path) -> dict:
    """Diagnostic only: two tiny fits, no outer CV result and no final selection."""
    root = Path(root).resolve()
    config, lock = verify_protocol(root)
    dev = _load_development(root, config)
    # Purely development subset, stratified; not for scientific reporting.
    from sklearn.model_selection import train_test_split
    positions = np.arange(len(dev.y))
    subset, _ = train_test_split(positions, train_size=240, stratify=dev.y,
                                 random_state=config["seeds"]["outer_cv"])
    X, y = dev.X.iloc[subset], dev.y.iloc[subset]
    fold = make_inner_splits(y, config["seeds"]["inner_cv"])[0]
    train_idx, val_idx = fold
    manual = load_training_candidates(root / "configs/manual_candidates.json")[0]
    random_c = load_training_candidates(root / "configs/random_candidates.json")[0]
    results = []
    for candidate in (manual, random_c):
        fit = train_mlp(X.iloc[train_idx], y.iloc[train_idx], candidate,
                        monitor_seed=config["seeds"]["early_stop"],
                        weight_seed=config["seeds"]["pytorch"],
                        data_order_seed=config["seeds"]["pytorch"], max_epochs=2)
        results.append({"candidate": candidate.id, "train_epochs": fit.stopped_epoch,
                        "ap": binary_metrics(y.iloc[val_idx],
                                             predict_proba(fit, X.iloc[val_idx]))["ap"]})
    report = {"WARNING": "DIAGNOSTIC ONLY. DO NOT REPORT AS NESTED CV.",
              "development_subsample": int(len(y)), "results": results}
    _write_json_atomic(root / "results/diagnostics/stage3_smoke.json", report)
    return report


def run_full(root: str | Path) -> dict:
    """The required 108+6+36 = 150 MLP fits, plus 6 reference-model fits.

    Checkpointed. Repeated invocation resumes from valid cached trial JSONs.
    Only development rows are exposed; the independent holdout is untouched.
    """
    root = Path(root).resolve()
    config, lock = verify_protocol(root)
    dev = _load_development(root, config)
    manual = load_training_candidates(root / "configs/manual_candidates.json")
    random_cs = load_training_candidates(root / "configs/random_candidates.json")
    validate_random_candidates(random_cs)
    inputs_sha = hashlib.sha256(json.dumps(lock["input_sha256"], sort_keys=True).encode()).hexdigest()
    torch.set_num_threads(1)  # fixed execution condition; logged in environment file
    out = root / "results/stage3"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final_hyperparameters.json").exists():
        raise RuntimeError("Full Stage 3 already complete. Do not rerun without explicit versioning.")
    _write_json_atomic(out / "environment.json", {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "pandas": pd.__version__,
        "cpu_threads": torch.get_num_threads(),
        "protocol_sha": inputs_sha,
    })

    all_inner = []
    all_summaries = []
    outer_rows = []
    outer_splits = make_outer_splits(dev.y, config["seeds"]["outer_cv"])
    for outer_num, (outer_train_pos, outer_eval_pos) in enumerate(outer_splits, 1):
        assert set(outer_train_pos).isdisjoint(set(outer_eval_pos))
        X_tr, y_tr = dev.X.iloc[outer_train_pos], dev.y.iloc[outer_train_pos]
        X_ev, y_ev = dev.X.iloc[outer_eval_pos], dev.y.iloc[outer_eval_pos]
        winners = {}
        for method, candidates in (("manual", manual), ("random", random_cs)):
            folder = f"outer_{outer_num}_{method}"
            inner_rows, inner_summary, selection = _run_inner_search(
                root, X_tr, y_tr, candidates, method, folder,
                inner_seed=config["seeds"]["inner_cv"] + outer_num * 1000,
                seed_offset=outer_num * 1000, config=config, protocol_sha=inputs_sha,
            )
            for item in inner_rows:
                item["outer_fold"] = outer_num
            all_inner.extend(inner_rows)
            inner_summary["method"] = method
            inner_summary["outer_fold"] = outer_num
            all_summaries.append(inner_summary)
            winners[method] = next(c for c in candidates if c.id == selection["winner"])
            pd.DataFrame(all_inner).to_csv(out / "inner_trial_results.csv", index=False)
            pd.concat(all_summaries).to_csv(out / "inner_candidate_summary.csv", index=False)
        # Outer train is refit ONLY AFTER AP-based choice from the matching inner folds.
        for method, candidate in winners.items():
            row = _record_trial(
                root, f"outer_{outer_num}_refit", f"{method}_{candidate.id}",
                X_tr, y_tr, X_ev, y_ev, candidate,
                monitor_seed=config["seeds"]["early_stop"] + outer_num * 1000 + 700,
                weight_seed=config["seeds"]["pytorch"] + outer_num * 1000 + 700,
                shuffle_seed=config["seeds"]["pytorch"] + outer_num * 1000 + 700,
                config=config, protocol_sha=inputs_sha,
            )
            outer_rows.append({"outer_fold": outer_num, "method": method,
                               "outer_train_n": len(outer_train_pos),
                               "outer_eval_n": len(outer_eval_pos), **row})
        # Reference models do not participate in inner search budgets.
        baseline_file = out / "trials" / f"outer_{outer_num}_baselines.json"
        if baseline_file.exists():
            cached = json.loads(baseline_file.read_text(encoding="utf-8"))
            if cached["protocol_sha"] != inputs_sha:
                raise RuntimeError("Stale reference-model cache")
            references = cached["results"]
        else:
            references = evaluate_references(X_tr, y_tr, X_ev, y_ev)
            _write_json_atomic(baseline_file, {"protocol_sha": inputs_sha, "results": references})
        for row in references:
            outer_rows.append({"outer_fold": outer_num, "outer_train_n": len(outer_train_pos),
                               "outer_eval_n": len(outer_eval_pos), **row})
        pd.DataFrame(outer_rows).to_csv(out / "outer_cv_results.csv", index=False)

    outer_df = pd.DataFrame(outer_rows)
    if outer_df.shape[0] != 12:
        raise RuntimeError("3 outer folds * (2 search methods + 2 baselines) expected")
    summarize_outer(outer_df).to_csv(out / "outer_cv_summary.csv", index=False)
    # Re-run BOTH full candidate searches on ALL development (3 inner folds * 12).
    final_rows, final_summaries, final_selections = [], [], {}
    for method, candidates in (("manual", manual), ("random", random_cs)):
        rows, summary, selection = _run_inner_search(
            root, dev.X, dev.y, candidates, method, f"development_{method}",
            inner_seed=config["seeds"]["inner_cv"] + 3000,
            seed_offset=3000, config=config, protocol_sha=inputs_sha,
        )
        final_rows.extend(rows)
        summary["method"] = method
        final_summaries.append(summary)
        final_selections[method] = selection
        pd.DataFrame(final_rows).to_csv(out / "development_inner_cv_results.csv", index=False)
        pd.concat(final_summaries).to_csv(out / "development_candidate_summary.csv", index=False)
    # The exact tie policy is declared in protocol_lock.json, before any outer result.
    method = sorted(final_selections,
                    key=lambda k: (-final_selections[k]["mean_ap"], 0 if k == "manual" else 1))[0]
    candidate_id = final_selections[method]["winner"]
    candidate = next(c for c in (manual if method == "manual" else random_cs) if c.id == candidate_id)
    final = {"selected_method": method, "selected_candidate": candidate_id,
             "development_inner_cv_mean_ap": final_selections[method]["mean_ap"],
             "manual_best_mean_ap": final_selections["manual"]["mean_ap"],
             "random_best_mean_ap": final_selections["random"]["mean_ap"],
             "candidate_config": {**asdict(candidate), "hidden_layers": list(candidate.hidden_layers)},
             "threshold": 0.5, "base_seed": config["base_seed"],
             "protocol_sha": inputs_sha,
             "note": "Stage 3 only; model and test predictions not generated. Test remains sealed."}
    _write_json_atomic(out / "final_hyperparameters.json", final)
    return final
