"""Freeze the six reproducible Random Search candidates before outer CV.

No model result influences this sampler. Manual M1--M6 are never modified.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.training import TrainingConfig, load_training_candidates

OPTIMIZERS = ("SGD+Momentum", "Adam", "AdamW")
LAYERS = ((16,), (32,), (64,), (64, 32), (128, 64))
SCALERS = ("StandardScaler", "MinMaxScaler", "RobustScaler")
WEIGHT_DECAYS = (0.0, 1e-5, 1e-4, 1e-3)
BATCH_SIZES = (32, 64, 128)
ACTIVATIONS = ("relu", "tanh")
DROPOUTS = (0.0, 0.2)
CLIPS = (False, True)


def generate_random_candidates(seed: int) -> list[TrainingConfig]:
    """Exactly two draws per optimizer; LR sampled uniformly in log10 domain."""
    rng = np.random.default_rng(seed)
    candidates = []
    for optimizer in OPTIMIZERS:
        lr_min, lr_max = (1e-3, 1e-1) if optimizer == "SGD+Momentum" else (1e-4, 1e-2)
        for _ in range(2):
            # Draw everything independently, with replacement, as a random search.
            layer = LAYERS[int(rng.integers(len(LAYERS)))]
            activation = ACTIVATIONS[int(rng.integers(len(ACTIVATIONS)))]
            lr = float(10 ** rng.uniform(np.log10(lr_min), np.log10(lr_max)))
            wd = WEIGHT_DECAYS[int(rng.integers(len(WEIGHT_DECAYS)))]
            batch = BATCH_SIZES[int(rng.integers(len(BATCH_SIZES)))]
            scaler = SCALERS[int(rng.integers(len(SCALERS)))]
            dropout = DROPOUTS[int(rng.integers(len(DROPOUTS)))]
            clip = CLIPS[int(rng.integers(len(CLIPS)))]
            candidates.append(TrainingConfig(
                hidden_layers=layer, optimizer=optimizer, learning_rate=lr,
                weight_decay=wd, batch_size=batch, scaler=scaler,
                dropout=dropout, clip=clip, activation=activation,
                scheduler=True, momentum=0.9,
            ))
    # Deterministically permute so IDs do not encode an optimizer's fixed ranking.
    positions = rng.permutation(6)
    return [TrainingConfig(**{**candidates[int(pos)].__dict__, "id": f"R{i + 1}"})
            for i, pos in enumerate(positions)]


def validate_random_candidates(candidates: list[TrainingConfig]) -> None:
    if len(candidates) != 6 or [c.id for c in candidates] != [f"R{i}" for i in range(1, 7)]:
        raise ValueError("R1--R6 exactly six fixed candidates expected")
    for opt in OPTIMIZERS:
        if sum(c.optimizer == opt for c in candidates) != 2:
            raise ValueError(f"Exactly 2 candidates required for {opt}")
    for c in candidates:
        low, high = (1e-3, 1e-1) if c.optimizer == "SGD+Momentum" else (1e-4, 1e-2)
        if not (low <= c.learning_rate <= high):
            raise ValueError("Learning rate outside allowed range")
        if (c.hidden_layers not in LAYERS or c.activation not in ACTIVATIONS or
                c.weight_decay not in WEIGHT_DECAYS or c.batch_size not in BATCH_SIZES or
                c.scaler not in SCALERS or c.dropout not in DROPOUTS or
                c.clip not in CLIPS or not c.scheduler or c.momentum != 0.9):
            raise ValueError("Random candidate outside the prescribed search space")


def save_random_candidates(path: str | Path, seed: int) -> list[TrainingConfig]:
    """Create-once. If it exists, validate it; do not silently overwrite it."""
    path = Path(path)
    expected = generate_random_candidates(seed)
    validate_random_candidates(expected)
    if path.exists():
        existing = load_training_candidates(path)
        validate_random_candidates(existing)
        if existing != expected:
            raise RuntimeError("Frozen R1--R6 differ from seeded generation. Do not overwrite.")
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{**c.__dict__, "hidden_layers": list(c.hidden_layers)} for c in expected]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return expected
