"""Kat-içi ön işleme: her fit sadece MLP'nin ağırlık fit alt kümesinde.

NOT: Bu modül EDA veya test verisine fit çağrısı yapmaz; çağıran eğitim
motoru fit/monitor ayrımından sonra fit() uygulamakla yükümlüdür.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from src.data import NUMERIC_FEATURES, CATEGORICAL_FEATURES


@dataclass(frozen=True)
class PreprocessingOptions:
    scaler: str = "StandardScaler"
    clip: bool = False
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Belirlenmiş kolonlarda kat-içi quantile kırpması; pdays korunur.

    Sayısal kolon dizilimi `NUMERIC_FEATURES` ile uyumlu olmak zorundadır.
    Kırpma limitleri eğitim fit verisinden hesaplanır; monitor/validation/test
    üzerinde yeniden öğrenilmez.
    """
    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99,
                 exempt_indices: tuple[int, ...] = ()):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.exempt_indices = exempt_indices

    def fit(self, X, y=None):
        a = np.asarray(X, dtype=np.float64)
        if a.ndim != 2:
            raise ValueError("QuantileClipper 2D sayısal matris bekler")
        if not (0 <= self.lower_quantile < self.upper_quantile <= 1):
            raise ValueError("Geçersiz clipping quantile sınırları")
        self.lower_ = np.quantile(a, self.lower_quantile, axis=0)
        self.upper_ = np.quantile(a, self.upper_quantile, axis=0)
        for idx in self.exempt_indices:
            self.lower_[idx] = -np.inf
            self.upper_[idx] = np.inf
        self.n_features_in_ = a.shape[1]
        return self

    def transform(self, X):
        if not hasattr(self, "lower_"):
            raise RuntimeError("Clipping fit() yapılmadan kullanılamaz")
        a = np.asarray(X, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.n_features_in_:
            raise ValueError("Clipping girdi boyutu değişti")
        return np.clip(a, self.lower_, self.upper_)


def validate_features(X: pd.DataFrame) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Özellikler pandas DataFrame olmalı")
    expected = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    if set(X.columns) != expected or len(X.columns) != len(expected):
        raise ValueError("X sadece 19 özellik içermeli; 'y' ve 'duration' kesinlikle yasaktır")


def build_preprocessor(options: PreprocessingOptions) -> ColumnTransformer:
    scalers = {
        "StandardScaler": StandardScaler,
        "MinMaxScaler": MinMaxScaler,
        "RobustScaler": RobustScaler,
    }
    if options.scaler not in scalers:
        raise ValueError(f"Desteklenmeyen scaler: {options.scaler}")
    if not (0 <= options.lower_quantile < options.upper_quantile <= 1):
        raise ValueError("Geçersiz clipping quantile sınırları")
    numeric_steps = [("median_imputer", SimpleImputer(strategy="median"))]
    if options.clip:
        numeric_steps.append(("clipper", QuantileClipper(
            options.lower_quantile, options.upper_quantile,
            exempt_indices=(NUMERIC_FEATURES.index("pdays"),),
        )))
    numeric_steps.append(("scaler", scalers[options.scaler]()))
    categorical_steps = [
        ("most_frequent_for_real_nan", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
    ]
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), list(NUMERIC_FEATURES)),
        ("categorical", Pipeline(categorical_steps), list(CATEGORICAL_FEATURES)),
    ], remainder="drop", sparse_threshold=0)


def transform_float32(preprocessor: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    validate_features(X)
    arr = np.asarray(preprocessor.transform(X), dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Ön işleme çıktısında NaN veya sonsuz değer var")
    return arr
