"""Stage 4.2 independent-test scoring — locked predictions are READ-ONLY.

Usage:
    python -m src.stage4_evaluation_cli check
    python -m src.stage4_evaluation_cli evaluate
    python -m src.stage4_evaluation_cli verify

The evaluate command accesses test y ONLY after a verified, pushed Git lock.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.final_models import PREDICTION_PATH, ARTIFACT_DIR, split_indices, validate_prediction_table
from src.final_evaluation import (
    BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED, EVAL_MANIFEST, OUTPUTS, PRIMARY_SEED,
    THRESHOLD, bootstrap_percentile_ci, error_tables, evaluate_tables, file_sha,
    make_charts, read_test_labels_only, write_report,
)
from src.stage4_cli import git, lock_check


EVAL_SOURCE_FILES = ("src/final_evaluation.py", "src/stage4_evaluation_cli.py",
                     "tests/test_stage4_evaluation.py", "03_final_test.ipynb")


def git_lock_commit(root: Path) -> str:
    """Find the first Git commit that ADDed the prediction CSV (not current HEAD)."""
    logs = git(root, "log", "--reverse", "--diff-filter=A", "--format=%H", "--", str(PREDICTION_PATH))
    commits = logs.splitlines()
    if len(commits) != 1:
        raise RuntimeError("Expected exactly one first-add commit for frozen predictions")
    lock_sha = commits[0]
    for rel in [str(PREDICTION_PATH), str(ARTIFACT_DIR / "phase1_lock_manifest.json")]:
        git(root, "cat-file", "-e", f"{lock_sha}:{rel}")
    return lock_sha


def assert_evaluation_gate(root: Path) -> dict:
    """All checks MUST succeed before any independent-test label access."""
    root = root.resolve()
    lock = lock_check(root)
    lock_sha = git_lock_commit(root)
    plan = json.loads((root / ARTIFACT_DIR / "phase1_plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / ARTIFACT_DIR / "phase1_lock_manifest.json").read_text(encoding="utf-8"))
    locked_paths = [str(PREDICTION_PATH), str(ARTIFACT_DIR / "phase1_plan.json"),
                    str(ARTIFACT_DIR / "phase1_lock_manifest.json"),
                    *manifest["file_sha256"].keys()]
    # Do not allow a newer commit to change any locked artifact.
    proc = subprocess.run(["git", "diff", "--quiet", lock_sha, "HEAD", "--", *sorted(set(locked_paths))],
                          cwd=root)
    if proc.returncode != 0:
        raise RuntimeError("Locked model/prediction artifacts differ from their first lock commit")
    for path in EVAL_SOURCE_FILES:
        git(root, "ls-files", "--error-unmatch", path)
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *EVAL_SOURCE_FILES], cwd=root).returncode:
        raise RuntimeError("Evaluation code/notebook has uncommitted changes; commit and push first")
    if subprocess.run(["git", "merge-base", "--is-ancestor", lock_sha, "HEAD"], cwd=root).returncode:
        raise RuntimeError("Lock commit must be an ancestor of current HEAD")
    if manifest["source_git_commit"] != plan["source_git_commit"]:
        raise RuntimeError("Selected model source provenance changed")
    raw = root / "data/bank-additional.csv"
    if not raw.exists() or file_sha(raw) != plan["raw_csv_sha256"]:
        raise RuntimeError("Raw dataset differs from frozen original")
    if plan["weight_seeds"] != [31435, 31436, 31437] or manifest["primary_seed"] != PRIMARY_SEED:
        raise RuntimeError("Final selected seeds are not the frozen values")
    if float(plan["threshold"]) != THRESHOLD:
        raise RuntimeError("Frozen threshold differs")
    return {"status": "EVALUATION GATE PASSED — LOCKED PREDICTIONS VERIFIED",
            "lock_commit": lock_sha, "source_commit": plan["source_git_commit"],
            "upstream": lock["remote_tracking_branch"], "n_test": lock["independent_test_n"],
            "threshold": THRESHOLD, "primary_seed": PRIMARY_SEED}


def verify_result_files(root: Path) -> dict:
    gate = assert_evaluation_gate(root)
    p = root / EVAL_MANIFEST
    if not p.is_file():
        raise FileNotFoundError("No final evaluation output yet; run 'evaluate' once")
    manifest = json.loads(p.read_text(encoding="utf-8"))
    if manifest["lock_commit"] != gate["lock_commit"]:
        raise RuntimeError("Evaluation results belong to another lock commit")
    for rel, digest in manifest["output_sha256"].items():
        if not (root / rel).is_file() or file_sha(root / rel) != digest:
            raise RuntimeError(f"Evaluation output missing or changed: {rel}")
    if set(manifest["output_sha256"]) != set(OUTPUTS):
        raise RuntimeError("Some output files are absent from the evaluation manifest")
    metrics = pd.read_csv(root / "results/test_metrics.csv")
    if len(metrics) != 5 or not metrics["primary"].astype(bool).sum() == 1:
        raise RuntimeError("Unexpected number of evaluated models")
    return {**gate, "status": "EVALUATION OUTPUTS VERIFIED",
            "outputs_verified": len(OUTPUTS), "metrics": "results/test_metrics.csv"}


def evaluate(root: Path) -> dict:
    # A hard wall: ZERO label reads or model metrics before this call succeeds.
    gate = assert_evaluation_gate(root)
    if (root / EVAL_MANIFEST).exists():
        return {**verify_result_files(root), "note": "Existing results kept; not recalculated"}
    if any((root / rel).exists() for rel in OUTPUTS):
        raise RuntimeError("Partial/stale evaluation files found. Do not overwrite; inspect first")
    _, test_idx = split_indices(root / "results/dataset_split.csv")
    predictions = pd.read_csv(root / PREDICTION_PATH)
    validate_prediction_table(predictions, test_idx)
    # First independent-test label access: AFTER lock check and output protections.
    y_test = read_test_labels_only(root / "data/bank-additional.csv", test_idx)
    metrics, confusion, seeds, seed_summary = evaluate_tables(predictions, y_test)
    probs = predictions[f"mlp_probability_seed_{PRIMARY_SEED}"].to_numpy(float)
    ci = bootstrap_percentile_ci(y_test, probs, repetitions=BOOTSTRAP_REPETITIONS, seed=BOOTSTRAP_SEED)
    errors, cases = error_tables(root, predictions, y_test)
    figs = make_charts(root, y_test, predictions, metrics, confusion, seeds)
    outputs = write_report(root, {
        "test_metrics": metrics, "seed_stability": seeds, "seed_summary": seed_summary,
        "bootstrap": ci, "confusion": confusion, "errors": errors, "error_cases": cases,
    }, figs)
    record = {"phase": "Stage 4.2 — one-time independent test assessment",
              "lock_commit": gate["lock_commit"], "source_commit": gate["source_commit"],
              "threshold": THRESHOLD, "primary_seed": PRIMARY_SEED,
              "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_valid_repetitions": BOOTSTRAP_REPETITIONS,
              "n_test": len(y_test), "positive_n": int(y_test.sum()),
              "models": metrics.model.tolist(), "model_selection_after_test": False,
              "statement": "Frozen predictions only; no model fitting, threshold tuning or hyperparameter selection",
              "output_sha256": outputs}
    manifest_path = root / EVAL_MANIFEST
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    primary = metrics.loc[metrics.model.eq(f"MLP seed {PRIMARY_SEED}")].iloc[0]
    return {**gate, "status": "INDEPENDENT TEST EVALUATION RECORDED",
            "primary_ap": float(primary.ap), "primary_roc_auc": float(primary.roc_auc),
            "primary_f1": float(primary.f1), "n_positive": int(y_test.sum()),
            "outputs": len(outputs), "result_manifest": EVAL_MANIFEST}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "evaluate", "verify"])
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    outcome = (assert_evaluation_gate(root) if args.command == "check" else
               evaluate(root) if args.command == "evaluate" else verify_result_files(root))
    print(json.dumps(outcome, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
