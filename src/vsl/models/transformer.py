"""Transformer encoder classifier.

Validates: Requirements 6.1, 12.1.
Design: Component 6 Model Architectures - Transformer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from vsl.models.base import SignClassifier, masked_mean_pool, validate_keypoint_batch

__all__ = ["TransformerClassifier", "TransformerConfig"]


@dataclass(frozen=True, slots=True)
class TransformerConfig:
    k: int
    d: int
    num_classes: int = 546
    d_model: int = 320
    num_layers: int = 4
    nhead: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_len: int = 512


class TransformerClassifier(SignClassifier):
    """Projection + sinusoidal positions + pre-norm transformer encoder."""

    expects_lengths = True
    mobile_compatible: bool = True

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if config.k < 1 or config.d < 2 or config.num_classes < 1:
            raise ValueError("k, d, and num_classes must be positive; d must be >= 2")
        if config.d_model % config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.config = config
        self.num_classes = int(config.num_classes)
        self.input_dim = int(config.k * config.d)
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.num_layers)
        self.head = nn.Linear(config.d_model, config.num_classes)
        self.register_buffer("positional_encoding", _sinusoidal_encoding(config.max_len, config.d_model))

    def forward(self, kpts: Tensor, lengths: Tensor) -> Tensor:
        validate_keypoint_batch(kpts, lengths, k=self.config.k, d=self.config.d)
        x = torch.nan_to_num(kpts).flatten(start_dim=2)
        x = self.proj(x)
        x = x + self._positions(x.shape[1], x.device, x.dtype)
        key_padding_mask = _key_padding_mask(lengths.to(device=x.device, dtype=torch.long), x.shape[1])
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        pooled = masked_mean_pool(x, lengths.to(device=x.device, dtype=torch.long))
        return self.head(pooled)

    def _positions(self, t_steps: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        if t_steps > self.positional_encoding.shape[0]:
            return _sinusoidal_encoding(t_steps, self.config.d_model).to(device=device, dtype=dtype)[None, :, :]
        return self.positional_encoding[:t_steps].to(device=device, dtype=dtype)[None, :, :]


def _key_padding_mask(lengths: Tensor, t_steps: int) -> Tensor:
    return torch.arange(t_steps, device=lengths.device)[None, :] >= lengths[:, None]


def _sinusoidal_encoding(max_len: int, d_model: int) -> Tensor:
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe
