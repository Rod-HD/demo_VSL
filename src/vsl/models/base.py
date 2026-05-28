"""Common model contract for sign classifiers.

Validates: Requirements 6.1, 12.1, 12.4.
Design: Component 6 Model Architectures - Common interface.
"""

from __future__ import annotations

from abc import abstractmethod

import torch
from torch import Tensor, nn

__all__ = ["SignClassifier", "masked_mean_pool", "validate_keypoint_batch"]


class SignClassifier(nn.Module):
    """Base class for keypoint sequence classifiers."""

    num_classes: int
    input_dim: int
    expects_lengths: bool
    mobile_compatible: bool | str

    @abstractmethod
    def forward(self, kpts: Tensor, lengths: Tensor) -> Tensor:
        """Return logits with shape ``(B, num_classes)``."""


def validate_keypoint_batch(kpts: Tensor, lengths: Tensor, *, k: int, d: int) -> None:
    """Validate the stable model input contract."""
    if kpts.ndim != 4:
        raise ValueError(f"kpts must have shape (B, T, K, D), got ndim={kpts.ndim}")
    if kpts.shape[2] != k or kpts.shape[3] != d:
        raise ValueError(f"kpts shape expected K={k}, D={d}; got {tuple(kpts.shape[2:])}")
    if lengths.ndim != 1 or lengths.shape[0] != kpts.shape[0]:
        raise ValueError("lengths must have shape (B,) aligned with kpts batch")
    if torch.any(lengths <= 0):
        raise ValueError("lengths must be positive")
    if torch.any(lengths > kpts.shape[1]):
        raise ValueError("lengths cannot exceed sequence length T")


def masked_mean_pool(x: Tensor, lengths: Tensor) -> Tensor:
    """Mean-pool ``x`` over valid timesteps using integer lengths."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape (B, T, C), got ndim={x.ndim}")
    t_steps = x.shape[1]
    mask = torch.arange(t_steps, device=x.device)[None, :] < lengths[:, None]
    mask = mask.to(dtype=x.dtype).unsqueeze(-1)
    summed = (x * mask).sum(dim=1)
    denom = lengths.to(dtype=x.dtype, device=x.device).clamp_min(1).unsqueeze(-1)
    return summed / denom
