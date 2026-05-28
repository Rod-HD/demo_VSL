"""Transfer-learning helpers for two-stage training.

Validates: Requirement 6.5.
Design: Component 7 Training - Transfer learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from vsl.models import SignClassifier

__all__ = ["FreezeSchedule", "replace_classifier_head", "set_backbone_trainable"]


@dataclass(frozen=True, slots=True)
class FreezeSchedule:
    freeze_epochs: int = 5
    finetune_lr_scale: float = 0.1


def replace_classifier_head(model: SignClassifier, num_classes: int) -> None:
    """Replace ``model.head`` with a fresh Linear layer for a new class count."""
    if not hasattr(model, "head") or not isinstance(model.head, nn.Linear):
        raise ValueError("model must expose a Linear head attribute")
    in_features = int(model.head.in_features)
    device = model.head.weight.device
    model.head = nn.Linear(in_features, num_classes).to(device)
    model.num_classes = int(num_classes)


def set_backbone_trainable(model: SignClassifier, trainable: bool) -> None:
    """Freeze or unfreeze all parameters except the classifier head."""
    for name, param in model.named_parameters():
        param.requires_grad = bool(trainable or name.startswith("head."))


def load_pretrained_backbone(model: SignClassifier, checkpoint_path: str | Path) -> None:
    """Load compatible pretrained weights, ignoring the old classifier head."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    filtered = {key: value for key, value in state.items() if not key.startswith("head.")}
    model.load_state_dict(filtered, strict=False)
