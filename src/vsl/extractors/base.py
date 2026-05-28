"""Common contracts for keypoint extraction backends.

This module defines the stable interface shared by MediaPipe Holistic,
MMPose RTMPose, and test/mock extractors. Downstream stages should depend
on these contracts rather than backend-specific output objects.

Validates: Requirements 3.1, 3.2.
Design: Component 3 Keypoint Extraction Backends - Common contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = ["KeypointExtractor", "KeypointSequence"]


FloatArray = NDArray[np.floating]


@dataclass(frozen=True, slots=True)
class KeypointSequence:
    """One extracted keypoint sequence and its aligned metadata.

    Attributes:
        keypoints: Float array with shape ``(T, K, D)`` where ``T`` is the
            decoded frame count, ``K`` is the configured keypoint schema
            size, and ``D >= 2`` is the coordinate dimensionality.
        confidence: Float array with shape ``(T, K)`` aligned to
            ``keypoints`` in frame and keypoint index order.
        timestamps: Float array with shape ``(T,)`` containing per-frame
            timestamps in seconds.
        fps: Source-video frames per second.
        source_video: Source video path as a string for stable metadata
            serialization.
        extractor_name: Backend name, for example ``"mediapipe"``.
        extractor_version: Backend/library version.
        schema_name: Configured schema name.
    """

    keypoints: FloatArray
    confidence: FloatArray
    timestamps: FloatArray
    fps: float
    source_video: str
    extractor_name: str
    extractor_version: str
    schema_name: str

    def __post_init__(self) -> None:
        keypoints = np.asarray(self.keypoints, dtype=np.float32)
        confidence = np.asarray(self.confidence, dtype=np.float32)
        timestamps = np.asarray(self.timestamps, dtype=np.float64)

        if keypoints.ndim != 3:
            raise ValueError(
                "keypoints must have shape (T, K, D); "
                f"got array with ndim={keypoints.ndim}"
            )
        t_frames, n_keypoints, coord_dim = keypoints.shape
        if t_frames < 1:
            raise ValueError("keypoints must contain at least one frame")
        if n_keypoints < 1:
            raise ValueError("keypoints must contain at least one keypoint")
        if coord_dim < 2:
            raise ValueError(
                "keypoints coordinate dimension D must be at least 2; "
                f"got D={coord_dim}"
            )
        if confidence.shape != (t_frames, n_keypoints):
            raise ValueError(
                "confidence must have shape (T, K) aligned with keypoints; "
                f"got {confidence.shape}, expected {(t_frames, n_keypoints)}"
            )
        if timestamps.shape != (t_frames,):
            raise ValueError(
                "timestamps must have shape (T,) aligned with keypoints; "
                f"got {timestamps.shape}, expected {(t_frames,)}"
            )
        if not np.isfinite(float(self.fps)) or float(self.fps) <= 0:
            raise ValueError(f"fps must be a positive finite number; got {self.fps!r}")
        if not self.source_video:
            raise ValueError("source_video must be non-empty")
        if not self.extractor_name:
            raise ValueError("extractor_name must be non-empty")
        if not self.extractor_version:
            raise ValueError("extractor_version must be non-empty")
        if not self.schema_name:
            raise ValueError("schema_name must be non-empty")

        object.__setattr__(self, "keypoints", keypoints)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "fps", float(self.fps))

    @property
    def schema_dim(self) -> tuple[int, int]:
        """Return the ``(K, D)`` dimensions represented by this sequence."""
        return int(self.keypoints.shape[1]), int(self.keypoints.shape[2])

    @property
    def frame_count(self) -> int:
        """Return the number of frames ``T`` in the sequence."""
        return int(self.keypoints.shape[0])


class KeypointExtractor(ABC):
    """Abstract base class for keypoint extraction backends."""

    @abstractmethod
    def extract(self, video_path: Path) -> KeypointSequence:
        """Extract a keypoint sequence from ``video_path``."""

    @property
    @abstractmethod
    def schema_name(self) -> str:
        """Configured output schema name."""

    @property
    @abstractmethod
    def schema_dim(self) -> tuple[int, int]:
        """Configured output dimensions as ``(K, D)``."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Extractor backend version string."""
