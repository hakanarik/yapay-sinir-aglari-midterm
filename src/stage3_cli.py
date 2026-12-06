"""Usage: python -m src.stage3_cli {prepare|smoke|run} --root ."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from src.nested_cv import INPUT_FILES, prepare_protocol, run_full, run_smoke, verify_protocol


def require_committed_protocol(root: Path) -> str:
    """Do not allow outer evaluation until all frozen inputs are committed."""
    root = root.resolve()
    check = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root,
                           capture_output=True, text=True)
    if check.returncode != 0 or Path(check.stdout.strip()).resolve() != root:
        raise RuntimeError("Stage 3 requires a Git repository rooted at the project directory")
    inputs = list(INPUT_FILES) + ["results/stage3/protocol_lock.json"]
    for relpath in inputs:
        result = subprocess.run(["git", "ls-files", "--error-unmatch", relpath],
                                cwd=root, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Protocol file must be committed before running nested CV: {relpath}")
    unchanged = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *inputs], cwd=root)
    if unchanged.returncode:
        raise RuntimeError("Protocol inputs changed after the last commit; commit before nested CV")
    hash_result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                 check=True, capture_output=True, text=True)
    return hash_result.stdout.strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description="MLP Stage 3 research experiment")
    parser.add_argument("command", choices=["prepare", "verify", "smoke", "run"])
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_protocol(args.root)
        print("Frozen 6 manual + 6 random candidates; protocol_lock.json written.")
        print("DO NOT run full CV until candidate/config/lock changes are committed.")
    elif args.command == "verify":
        _, lock = verify_protocol(args.root)
        result = {"status": "PROTOCOL VERIFIED", "base_seed": lock["base_seed"]}
    elif args.command == "smoke":
        result = run_smoke(args.root)
    else:
        sha = require_committed_protocol(args.root)
        print(f"Committed protocol at Git SHA: {sha}")
        result = run_full(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
