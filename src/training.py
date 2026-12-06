"""MLP eğitim motoru: fit / early-stop monitor ayrımı, BCE, scheduler, restore.

Bu API inner-validation veya outer-evaluation etiketlerini almaz. Yalnızca
kendisine verilen eğitim kümesinden %15 monitor ayırır. Ön işleme fit'i,
model ağırlıklarının güncellendiği alt küme üzerinde yapılır.
"""
from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.mlp import BinaryMLP
from src.preprocessing import (PreprocessingOptions, build_preprocessor,
                               transform_float32, validate_features)


@dataclass(frozen=True)
class TrainingConfig:
    id: str = "M1"
    hidden_layers: tuple[int, ...] = (32,)
    optimizer: str = "AdamW"         # AdamW, Adam, SGD+Momentum
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    momentum: float = 0.9
    batch_size: int = 64
    activation: str = "relu"
    dropout: float = 0.0
    scaler: str = "StandardScaler"
    clip: bool = False
    scheduler: bool = True


@dataclass
class TrainingResult:
    model: BinaryMLP
    preprocessor: object
    history: pd.DataFrame
    config: TrainingConfig
    best_epoch: int
    stopped_epoch: int
    best_monitor_loss: float
    restored_monitor_loss: float
    train_seconds: float
    fit_positions: np.ndarray
    monitor_positions: np.ndarray
    input_dim: int
    parameter_count: int
    stopped_early: bool
    device: str


def load_training_candidates(path: str | Path) -> list[TrainingConfig]:
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    return [TrainingConfig(**{**d, "hidden_layers": tuple(d["hidden_layers"])}) for d in content]


def split_fit_monitor(y: pd.Series | np.ndarray, seed: int, fraction: float = 0.15):
    values = np.asarray(y, dtype=int).reshape(-1)
    if len(np.unique(values)) != 2:
        raise ValueError("Fit/monitor ayrımında her iki sınıf bulunmalı")
    if not (0 < fraction < 1):
        raise ValueError("Monitor oranı (0,1) arasında olmalı")
    fit, monitor = train_test_split(
        np.arange(len(values)), test_size=fraction, random_state=seed, stratify=values
    )
    return np.asarray(fit), np.asarray(monitor)


def _optimizer(model: nn.Module, config: TrainingConfig):
    opts = {"AdamW", "Adam", "SGD+Momentum"}
    if config.optimizer not in opts:
        raise ValueError(f"Optimizer şunlardan biri olmalı: {opts}")
    if config.learning_rate <= 0 or config.weight_decay < 0 or config.batch_size < 1:
        raise ValueError("LR, WD veya batch size geçersiz")
    if config.optimizer == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    if config.optimizer == "Adam":
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                weight_decay=config.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=config.learning_rate,
                           momentum=config.momentum, weight_decay=config.weight_decay)


def train_mlp(
    X: pd.DataFrame, y: pd.Series | np.ndarray, config: TrainingConfig, *,
    monitor_seed: int, weight_seed: int, data_order_seed: int,
    max_epochs: int = 150, early_stopping_patience: int = 15,
    scheduler_patience: int = 5, scheduler_factor: float = 0.5,
    scheduler_min_lr: float = 1e-5,
    clip_lower: float = 0.01, clip_upper: float = 0.99,
    device: str = "cpu", log_path: str | Path | None = None,
) -> TrainingResult:
    validate_features(X)
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    if len(X) != len(y_arr) or set(np.unique(y_arr)) != {0, 1}:
        raise ValueError("X/y boyutu ve ikili etiketler geçerli olmalı")
    if max_epochs < 1 or max_epochs > 150 or early_stopping_patience < 1:
        raise ValueError("Epoch üst sınırı 150; patience pozitif olmalı")
    if config.scheduler and (scheduler_patience < 0 or not 0 < scheduler_factor < 1):
        raise ValueError("Scheduler parametreleri geçersiz")

    fit_pos, monitor_pos = split_fit_monitor(y_arr, seed=monitor_seed)
    X_fit = X.iloc[fit_pos]
    X_monitor = X.iloc[monitor_pos]
    preproc = build_preprocessor(PreprocessingOptions(
        scaler=config.scaler, clip=config.clip,
        lower_quantile=clip_lower, upper_quantile=clip_upper,
    ))
    # TEK fit noktası. Doğrulama/monitor veya bağımsız testte fit ASLA yok.
    preproc.fit(X_fit)
    X_fit_array = transform_float32(preproc, X_fit)
    X_monitor_array = transform_float32(preproc, X_monitor)
    fit_labels = y_arr[fit_pos].astype(np.float32)
    monitor_labels = y_arr[monitor_pos].astype(np.float32)

    target_device = torch.device(device)
    if target_device.type != "cpu":
        if target_device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS mevcut değil; device='cpu' seçin")
        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA mevcut değil; device='cpu' seçin")

    # Ağırlık seed'i ile eğitim/dropout ve shuffle seed'leri ayrı tutulur.
    # Böylece final 3-seed deneyinde (sabit shuffle ile) ağırlık başlangıcı izole edilir.
    devices = list(range(torch.cuda.device_count())) if target_device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(weight_seed))
        model = BinaryMLP(X_fit_array.shape[1], hidden_layers=config.hidden_layers,
                          activation=config.activation, dropout=config.dropout).to(target_device)
    torch.manual_seed(int(data_order_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(data_order_seed))

    tensor_x = torch.from_numpy(X_fit_array)
    tensor_y = torch.from_numpy(fit_labels)
    data_generator = torch.Generator(device="cpu").manual_seed(int(data_order_seed))
    loader = DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=config.batch_size,
                        shuffle=True, generator=data_generator, num_workers=0)
    monitor_x = torch.from_numpy(X_monitor_array).to(target_device)
    monitor_y = torch.from_numpy(monitor_labels).to(target_device)
    criterion = nn.BCEWithLogitsLoss()
    optim = _optimizer(model, config)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="min", factor=scheduler_factor, patience=scheduler_patience,
        min_lr=scheduler_min_lr,
    ) if config.scheduler else None)
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_weights = None
    wait = 0
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss, total_count = 0.0, 0
        lr_used = float(optim.param_groups[0]["lr"])
        for bx, by in loader:
            bx, by = bx.to(target_device), by.to(target_device)
            optim.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"{config.id}: Eğitim kaybı nonfinite, epoch={epoch}")
            loss.backward()
            optim.step()
            total_loss += float(loss.item()) * len(by)
            total_count += len(by)
        avg_train_loss = total_loss / total_count
        model.eval()
        with torch.no_grad():
            monitor_loss = float(criterion(model(monitor_x), monitor_y).item())
        if not np.isfinite(monitor_loss):
            raise FloatingPointError(f"{config.id}: Monitor kaybı nonfinite, epoch={epoch}")

        if monitor_loss < best_loss - 1e-12:
            best_loss, best_epoch = monitor_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if scheduler is not None:
            scheduler.step(monitor_loss)  # HER epoch sonunda, monitor BCE kaybıyla
        history.append({
            "candidate_id": config.id, "epoch": epoch,
            "train_bce_loss": avg_train_loss, "monitor_bce_loss": monitor_loss,
            "lr_used": lr_used, "lr_next_epoch": float(optim.param_groups[0]["lr"]),
            "best_epoch_so_far": best_epoch, "non_improving_epochs": wait,
        })
        if wait >= early_stopping_patience:
            break
    elapsed = time.perf_counter() - start
    if best_weights is None:
        raise RuntimeError("Eğitim herhangi bir geçerli best weights bulamadı")
    model.load_state_dict(best_weights)  # zorunlu: best weights restore
    model.eval()
    with torch.no_grad():
        restored_loss = float(criterion(model(monitor_x), monitor_y).item())
    log_df = pd.DataFrame(history)
    if log_path is not None:
        dest = Path(log_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        log_df.to_csv(dest, index=False)
    return TrainingResult(
        model=model, preprocessor=preproc, history=log_df, config=config,
        best_epoch=best_epoch, stopped_epoch=epoch,
        best_monitor_loss=best_loss, restored_monitor_loss=restored_loss,
        train_seconds=elapsed, fit_positions=fit_pos, monitor_positions=monitor_pos,
        input_dim=X_fit_array.shape[1], parameter_count=model.trainable_parameters,
        stopped_early=(epoch < max_epochs), device=str(target_device),
    )


@torch.no_grad()
def predict_proba(trained: TrainingResult, X: pd.DataFrame) -> np.ndarray:
    """Hazır modeli kullanır; hiçbir ön işleme fit işlemi yapmaz."""
    array = transform_float32(trained.preprocessor, X)
    trained.model.eval()
    target_device = next(trained.model.parameters()).device
    output = trained.model(torch.from_numpy(array).to(target_device))
    return torch.sigmoid(output).cpu().numpy().reshape(-1)
