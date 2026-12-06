"""Only Stage 4.1. Never computes test scores or reads independent test labels.

python -m src.stage4_cli prepare
python -m src.stage4_cli fit
python -m src.stage4_cli verify
python -m src.stage4_cli lock-check  # AFTER dedicated commit + push
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from src.final_models import (ARTIFACT_DIR, PREDICTION_PATH, atomic_json,
                              expected_input_hashes, fit_and_predict, make_plan,
                              verify_outputs)


def git(root: Path, *args: str, check=True) -> str:
    proc = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if proc.returncode and check:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip() if proc.returncode == 0 else ""


def committed_source(root: Path) -> str:
    repo = git(root, "rev-parse", "--show-toplevel")
    if Path(repo).resolve() != root.resolve():
        raise RuntimeError("Commands must run at Git repository root")
    files = [*expected_input_hashes(root), "tests/test_stage4.py", "03_final_test.ipynb"]
    for f in files:
        git(root, "ls-files", "--error-unmatch", f)
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *files], cwd=root).returncode:
        raise RuntimeError("Stage 4.1 source/config changed without commit")
    return git(root, "rev-parse", "HEAD")


def lock_check(root: Path) -> dict:
    verified = verify_outputs(root)
    plan = json.loads((root / ARTIFACT_DIR / "phase1_plan.json").read_text(encoding="utf-8"))
    head = committed_source(root)
    if head == plan["source_git_commit"]:
        raise RuntimeError("No dedicated prediction-lock commit yet")
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", plan["source_git_commit"], head], cwd=root)
    if ancestor.returncode:
        raise RuntimeError("Source commit must be ancestor of prediction lock commit")
    manifest = json.loads((root / ARTIFACT_DIR / "phase1_lock_manifest.json").read_text(encoding="utf-8"))
    paths = [str(PREDICTION_PATH), str(ARTIFACT_DIR / "phase1_plan.json"),
             str(ARTIFACT_DIR / "phase1_lock_manifest.json"), *manifest["file_sha256"]]
    for f in sorted(set(paths)):
        git(root, "ls-files", "--error-unmatch", f)
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=root).returncode:
        raise RuntimeError("Locked files changed since the lock commit")
    # Require remote pushed when an upstream is configured; no external network call.
    upstream = git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}", check=False)
    if not upstream:
        upstream = "origin/" + git(root, "branch", "--show-current")
        if not git(root, "rev-parse", upstream, check=False):
            raise RuntimeError("No Git upstream or origin tracking branch. Push prediction lock commit first")
    upstream_sha = git(root, "rev-parse", upstream)
    if upstream_sha != head:
        raise RuntimeError(f"Prediction commit not pushed to {upstream}; run git push")
    verified.update({"status": "LOCK COMMIT VERIFIED AND PRESENT AT TRACKING UPSTREAM",
                     "lock_commit": head, "remote_tracking_branch": upstream})
    return verified


def main(argv=None):
    p = argparse.ArgumentParser(description="Stage 4.1 label-blind final prediction lock")
    p.add_argument("command", choices=("prepare", "fit", "verify", "lock-check"))
    p.add_argument("--root", type=Path, default=Path("."))
    args = p.parse_args(argv)
    root = args.root.resolve()
    if args.command == "prepare":
        source_sha = committed_source(root)
        result = make_plan(root, source_sha)
        plan_path = root / ARTIFACT_DIR / "phase1_plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != result:
            raise RuntimeError("Previous Stage 4 plan differs; do not overwrite")
        atomic_json(plan_path, result)
        result = {"status": "LABEL-BLIND PLAN PREPARED", "source_commit": source_sha,
                  "candidate": result["selected_candidate"], "seeds": result["weight_seeds"]}
    elif args.command == "fit":
        sha = committed_source(root)
        result = fit_and_predict(root, sha)
    elif args.command == "verify":
        result = verify_outputs(root)
    else:
        result = lock_check(root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
