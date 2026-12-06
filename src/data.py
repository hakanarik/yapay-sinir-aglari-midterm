"""Aşama 1: UCI Bank Marketing veri protokolü (yalnızca bank-additional.csv)."""
from __future__ import annotations

import hashlib
import io
import json
import platform
import random
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
EXPECTED_COLUMNS = (
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx",
    "cons.conf.idx", "euribor3m", "nr.employed", "y",
)
NUMERIC_FEATURES = (
    "age", "campaign", "pdays", "previous", "emp.var.rate",
    "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
)
CATEGORICAL_FEATURES = tuple(
    c for c in EXPECTED_COLUMNS if c not in {*NUMERIC_FEATURES, "duration", "y"}
)
LABEL_MAP = {"no": 0, "yes": 1}


@dataclass(frozen=True)
class DevelopmentData:
    X: pd.DataFrame
    y: pd.Series
    row_indices: np.ndarray
    split: pd.DataFrame
    manifest: dict


def load_config(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    assert config["base_seed"] == 31426, "Öğrenci numarasından hesaplanan seed farklı!"
    # Alt-seed tanımının yanlışlıkla bozulmasını engelle.
    expected = {
        "python": 31427, "numpy": 31428, "pytorch": 31429,
        "split": 31430, "outer_cv": 31431, "inner_cv": 31432,
        "random_search": 31433, "early_stop": 31434,
        "final_model_seeds": [31435, 31436, 31437], "bootstrap": 31438,
    }
    assert config["seeds"] == expected, "Dondurulmuş alt-seed sözlüğü değişmiş!"
    return config


def set_global_seeds(config: dict) -> None:
    random.seed(config["seeds"]["python"])
    np.random.seed(config["seeds"]["numpy"])
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(config["seeds"]["pytorch"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seeds"]["pytorch"])


def _extract_small_csv(outer_zip: bytes) -> bytes:
    """UCI dış arşivindeki *küçük* bank-additional.csv'yi seçer."""
    with zipfile.ZipFile(io.BytesIO(outer_zip)) as outer:
        # Bazı arşiv dağıtımlarında küçük CSV doğrudan yer alabilir.
        direct = [n for n in outer.namelist() if Path(n).name == "bank-additional.csv"]
        if direct:
            return outer.read(direct[0])
        nested = [n for n in outer.namelist() if Path(n).name == "bank-additional.zip"]
        if len(nested) != 1:
            raise ValueError("UCI arşivinde bank-additional.zip bulunamadı (full sürümü kullanılmaz).")
        with zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) as inner:
            found = [n for n in inner.namelist() if Path(n).name == "bank-additional.csv"]
            if len(found) != 1:
                raise ValueError("İç arşivde bank-additional.csv bulunamadı.")
            return inner.read(found[0])


def ensure_small_dataset(path: str | Path, download: bool = True) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    if not download:
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(UCI_URL, timeout=60)
        response.raise_for_status()
        csv_bytes = _extract_small_csv(response.content)
    except (requests.RequestException, zipfile.BadZipFile, ValueError) as exc:
        raise RuntimeError(
            "Resmî UCI veri seti indirilemedi. Tarayıcıdan UCI Bank Marketing sayfasındaki "
            "bank-additional.zip dosyasını indirip içindeki bank-additional.csv dosyasını "
            f"{path} konumuna koyun. Kaynak: {UCI_URL}"
        ) from exc
    path.write_bytes(csv_bytes)
    return path


def load_raw_dataset(path: str | Path, download: bool = True) -> pd.DataFrame:
    csv_path = ensure_small_dataset(path, download=download)
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8")
    if df.shape != (4119, 21):
        raise ValueError(f"Yanlış dataset/sürüm: {df.shape}; beklenen (4119, 21).")
    if set(df.columns) != set(EXPECTED_COLUMNS):
        raise ValueError(f"Beklenmedik kolonlar: {sorted(set(df.columns) ^ set(EXPECTED_COLUMNS))}")
    if set(df["y"].dropna().unique()) != set(LABEL_MAP):
        raise ValueError("y alanındaki sınıflar beklenen {'no', 'yes'} değil.")
    if not isinstance(df.index, pd.RangeIndex):
        raise ValueError("Orijinal 0..4118 satır indeksleri korunmalı.")
    return df


def duplicate_audit(df: pd.DataFrame) -> dict:
    # Bütün kolonların birebir eşitliği ve yalnızca girdi özelliklerinin eşitliği ayrı tutulur.
    return {
        "exact_duplicate_extra_rows": int(df.duplicated(keep="first").sum()),
        "exact_duplicate_group_rows": int(df.duplicated(keep=False).sum()),
        "same_feature_extra_rows": int(df.drop(columns=["y"]).duplicated(keep="first").sum()),
    }


def create_or_load_split(
    raw: pd.DataFrame,
    results_dir: str | Path,
    config: dict,
    raw_csv_path: str | Path,
) -> tuple[pd.DataFrame, dict]:
    """Sınıf oranını koruyan bölünmeyi bir kez oluşturur; tekrar çalışmada değiştirmez."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    split_path = results_dir / "dataset_split.csv"
    summary_path = results_dir / "split_summary.csv"
    manifest_path = results_dir / "split_manifest.json"
    csv_sha = hashlib.sha256(Path(raw_csv_path).read_bytes()).hexdigest()

    if split_path.exists() or manifest_path.exists() or summary_path.exists():
        if not (split_path.exists() and manifest_path.exists() and summary_path.exists()):
            raise RuntimeError("Split dosyalarının bir kısmı eksik. Bölünme elle yeniden üretilmemeli.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["raw_csv_sha256"] != csv_sha:
            raise RuntimeError("Ham veri SHA256 değişmiş; eski split yeniden kullanılamaz.")
        if manifest["split_seed"] != config["seeds"]["split"]:
            raise RuntimeError("Split seed değişmiş; eski split geçersiz.")
        if manifest["split_csv_sha256"] != hashlib.sha256(split_path.read_bytes()).hexdigest():
            raise RuntimeError("dataset_split.csv dosyası değiştirilmiş; deney protokolünü durdurun.")
        split = pd.read_csv(split_path)
    else:
        audit = duplicate_audit(raw)
        if audit["exact_duplicate_extra_rows"]:
            raise RuntimeError(
                f"Veride {audit['exact_duplicate_extra_rows']} tamamen aynı ek satır var. "
                "Bölünme öncesi tekrar protokolü belirleyin; otomatik silme yapılmadı."
            )
        idx = np.arange(len(raw), dtype=np.int64)
        dev_idx, test_idx = train_test_split(
            idx, test_size=0.20, random_state=config["seeds"]["split"],
            stratify=raw["y"].map(LABEL_MAP).to_numpy(),
        )
        split = pd.DataFrame({
            "original_row_index": idx,
            "split": np.where(np.isin(idx, dev_idx), "development", "test"),
        })
        assert set(dev_idx).isdisjoint(set(test_idx))
        assert sorted(np.r_[dev_idx, test_idx].tolist()) == idx.tolist()
        split.to_csv(split_path, index=False)
        audit = duplicate_audit(raw)
        manifest = {
            "source": UCI_URL,
            "variant": "bank-additional.csv ONLY",
            "rows": len(raw),
            "raw_csv_sha256": csv_sha,
            "split_csv_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
            "split_seed": config["seeds"]["split"],
            "development_n": len(dev_idx),
            "test_n": len(test_idx),
            "duplicate_audit": audit,
            "protocol": "Stratified 80/20; test is NOT used for EDA or model selection",
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Etiketleri satır düzeyinde açığa çıkarmayan SADECE bölünme dağılımı özeti.
        labels = raw["y"].map(LABEL_MAP)
        summary = pd.crosstab(split["split"], labels.rename("class"))
        summary = summary.reindex(index=["development", "test"], columns=[0, 1], fill_value=0)
        summary = summary.rename(columns={0: "no_count", 1: "yes_count"})
        summary["total"] = summary.sum(axis=1)
        summary["positive_ratio"] = summary["yes_count"] / summary["total"]
        summary.to_csv(summary_path, index_label="split")

    if list(split.columns) != ["original_row_index", "split"]:
        raise RuntimeError("dataset_split.csv beklenmeyen etiket/sütun içeriyor.")
    if split["original_row_index"].tolist() != list(range(len(raw))):
        raise RuntimeError("Original row indeksleri beklenen sıralamada değil.")
    if split["split"].value_counts().to_dict() != {"development": 3295, "test": 824}:
        raise RuntimeError("Bölünme büyüklükleri beklenenden farklı.")
    return split, manifest


def get_development_data(raw: pd.DataFrame, split: pd.DataFrame, manifest: dict) -> DevelopmentData:
    dev_idx = split.loc[split["split"].eq("development"), "original_row_index"].to_numpy()
    # Bu fonksiyonun dışına test y değerleri veya test özellikleri ASLA çıkmaz.
    dev = raw.iloc[dev_idx].copy()
    X = dev.drop(columns=["y", "duration"])
    y = dev["y"].map(LABEL_MAP).astype("int8")
    if X.shape[1] != 19 or "duration" in X.columns or "y" in X.columns:
        raise RuntimeError("Özellik şeması doğru değil; duration ve y çıkarılmalı.")
    if set(y.unique()) != {0, 1}:
        raise RuntimeError("Development kümesinde her iki sınıf da bulunmalı.")
    return DevelopmentData(X=X, y=y, row_indices=dev_idx, split=split, manifest=manifest)
