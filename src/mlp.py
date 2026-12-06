"""Tek logit çıkışlı PyTorch MLP — BCEWithLogitsLoss ile kullanılır."""
from __future__ import annotations

import torch
from torch import nn


class BinaryMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_layers: tuple[int, ...] = (32,),
                 activation: str = "relu", dropout: float = 0.0):
        super().__init__()
        if input_dim < 1 or not hidden_layers or any(h <= 0 for h in hidden_layers):
            raise ValueError("Girdi ve gizli katman boyutları pozitif olmalı")
        if activation not in {"relu", "tanh"} or not (0 <= dropout < 1):
            raise ValueError("Geçersiz activation/dropout")
        layers: list[nn.Module] = []
        sizes = [input_dim, *hidden_layers]
        for prev, current in zip(sizes[:-1], sizes[1:]):
            layers.append(nn.Linear(prev, current))
            layers.append(nn.ReLU() if activation == "relu" else nn.Tanh())
            if dropout:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(sizes[-1], 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)  # (n,), logits; sigmoid uygulanmaz

    @property
    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
