"""Common contracts for keypoint augmentation transforms.

Validates: Requirements 4.1, 4.6.
Design: Component 4 Augmentation Pipeline - Transform contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from vsl.extractors.base import KeypointSequence

__all__ = ["Transform", "clone_sequence"]


class Transform(ABC):
    """Abstract base class for label-preserving keypoint transforms."""

    @abstractmethod
    def __call__(self, seq: KeypointSequence, rng: np.random.Generator) -> KeypointSequence:
        """Apply this transform using ``rng`` and return a new sequence."""

    @abstractmethod
    def params_dict(self) -> dict[str, Any]:
        """Return serializable transform parameters for sidecars."""

    @abstractmethod
    def name(self) -> str:
        """Return a stable transform name for configs and metadata."""


def clone_sequence(
    seq: KeypointSequence,
    *,
    keypoints: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
) -> KeypointSequence:
    """Create a validated sequence that preserves immutable source metadata."""
    return KeypointSequence(
        keypoints=seq.keypoints.copy() if keypoints is None else keypoints,
        confidence=seq.confidence.copy() if confidence is None else confidence,
        timestamps=seq.timestamps.copy() if timestamps is None else timestamps,
        fps=seq.fps,
        source_video=seq.source_video,
        extractor_name=seq.extractor_name,
        extractor_version=seq.extractor_version,
        schema_name=seq.schema_name,
    )
