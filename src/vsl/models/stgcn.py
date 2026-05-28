"""ST-GCN style skeleton classifier.

Validates: Requirements 6.1, 12.1, 12.4.
Design: Component 6 Model Architectures - ST-GCN.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from vsl.augmentation.bone_topology import get_bone_table
from vsl.models.base import SignClassifier, validate_keypoint_batch

__all__ = ["STGCNClassifier", "STGCNConfig", "adjacency_from_schema"]


@dataclass(frozen=True, slots=True)
class STGCNConfig:
    k: int
    d: int
    schema_name: str
    num_classes: int = 546
    channels: tuple[int, int, int, int] = (64, 64, 128, 256)
    temporal_kernel: int = 9
    dropout: float = 0.1


class STGCNBlock(nn.Module):
    """Temporal convolution followed by fixed graph propagation."""

    def __init__(self, in_channels: int, out_channels: int, temporal_kernel: int, dropout: float) -> None:
        super().__init__()
        padding = temporal_kernel // 2
        self.temporal = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(temporal_kernel, 1),
            padding=(padding, 0),
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.residual: nn.Module
        if in_channels == out_channels:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        residual = self.residual(x)
        x = self.temporal(x)
        x = torch.matmul(x, adjacency)
        x = self.norm(x)
        x = self.activation(x + residual)
        return self.dropout(x)


class STGCNClassifier(SignClassifier):
    """Four-block ST-GCN over fixed per-schema adjacency."""

    expects_lengths = True
    mobile_compatible: str = "conditional"

    def __init__(self, config: STGCNConfig) -> None:
        super().__init__()
        if config.k < 1 or config.d < 2 or config.num_classes < 1:
            raise ValueError("k, d, and num_classes must be positive; d must be >= 2")
        if len(config.channels) != 4:
            raise ValueError("channels must contain four block widths")
        self.config = config
        self.num_classes = int(config.num_classes)
        self.input_dim = int(config.k * config.d)
        adjacency = adjacency_from_schema(config.schema_name, config.k)
        self.register_buffer("adjacency", adjacency)
        widths = (config.d, *config.channels)
        self.blocks = nn.ModuleList(
            STGCNBlock(widths[idx], widths[idx + 1], config.temporal_kernel, config.dropout)
            for idx in range(4)
        )
        self.head = nn.Linear(config.channels[-1], config.num_classes)

    def forward(self, kpts: Tensor, lengths: Tensor) -> Tensor:
        validate_keypoint_batch(kpts, lengths, k=self.config.k, d=self.config.d)
        x = torch.nan_to_num(kpts).permute(0, 3, 1, 2).contiguous()
        adjacency = self.adjacency.to(device=x.device, dtype=x.dtype)
        for block in self.blocks:
            x = block(x, adjacency)
        mask = _time_mask(lengths.to(device=x.device, dtype=torch.long), x.shape[2], x.dtype)
        x = (x * mask).sum(dim=(2, 3))
        denom = lengths.to(device=x.device, dtype=x.dtype).clamp_min(1) * x.new_tensor(float(self.config.k))
        pooled = x / denom.unsqueeze(1)
        return self.head(pooled)


def adjacency_from_schema(schema_name: str, k: int) -> Tensor:
    """Build row-normalized adjacency with self-loops from a schema bone table."""
    adjacency = torch.eye(k, dtype=torch.float32)
    for edge in get_bone_table(schema_name):
        if edge.parent >= k or edge.child >= k:
            continue
        adjacency[edge.parent, edge.child] = 1.0
        adjacency[edge.child, edge.parent] = 1.0
    degree = adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
    return adjacency / degree


def _time_mask(lengths: Tensor, t_steps: int, dtype: torch.dtype) -> Tensor:
    mask = torch.arange(t_steps, device=lengths.device)[None, :] < lengths[:, None]
    return mask.to(dtype=dtype)[:, None, :, None]
