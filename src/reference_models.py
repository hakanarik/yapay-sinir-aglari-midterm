"""Outer-CV reference models, without test data or model-selection leakage."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.metrics import binary_metrics
from src.preprocessing import PreprocessingOptions, build_preprocessor


def evaluate_references(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_eval: pd.DataFrame, y_eval: pd.Series,
    *, threshold: float = 0.5,
) -> list[dict]:
    """Fit preprocessing on OUTER TRAIN only; evaluate on OUTER EVAL once."""
    output = []
    for name, estimator in (
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=2000, random_state=31426)),
    ):
        pipeline = make_pipeline(build_preprocessor(PreprocessingOptions(scaler="StandardScaler")), estimator)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X_train, y_train)
        seconds = time.perf_counter() - started
        prob = pipeline.predict_proba(X_eval)[:, 1]
        result = {
            "method": name, "candidate_id": name,
            "train_seconds": seconds,
            "warnings": " | ".join(str(w.message) for w in caught),
            **binary_metrics(np.asarray(y_eval), prob, threshold=threshold),
        }
        output.append(result)
    return output
