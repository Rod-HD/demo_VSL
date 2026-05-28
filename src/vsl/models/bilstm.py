"""BiLSTM baseline classifier.

Validates: Requirements 6.1, 12.1.
Design: Component 6 Model Architectures - BiLSTM.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from vsl.models.base import SignClassifier, masked_mean_pool, validate_keypoint_batch

__all__ = ["BiLSTMClassifier", "BiLSTMConfig"]


@dataclass(frozen=True, slots=True)
class BiLSTMConfig:
    k: int
    d: int
    num_classes: int = 546
    d_model: int = 320
    hidden_size: int = 256
    num_layers: int = 2
    dropout: float = 0.1


class BiLSTMClassifier(SignClassifier):
    """Linear projection, 2-layer BiLSTM, masked mean-pool, classifier head."""

    expects_lengths = True
    mobile_compatible: bool = True

    def __init__(self, config: BiLSTMConfig) -> None:
        super().__init__()
        if config.k < 1 or config.d < 2 or config.num_classes < 1:
            raise ValueError("k, d, and num_classes must be positive; d must be >= 2")
        self.config = config
        self.num_classes = int(config.num_classes)
        self.input_dim = int(config.k * config.d)
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.lstm = nn.LSTM(
            input_size=config.d_model,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(config.hidden_size * 2, config.num_classes)

    def forward(self, kpts: Tensor, lengths: Tensor) -> Tensor:
        validate_keypoint_batch(kpts, lengths, k=self.config.k, d=self.config.d)
        x = torch.nan_to_num(kpts).flatten(start_dim=2)
        x = self.proj(x)
        x, _ = self.lstm(x)
        pooled = masked_mean_pool(x, lengths.to(device=x.device, dtype=torch.long))
        return self.head(pooled)
