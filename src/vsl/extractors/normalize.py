"""Coordinate normalization for keypoint sequences.

Validates: Requirements 13.3, 13.4.
Design: Component 3 - Coordinate Normalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["NormalizationIndices", "normalize_keypoints", "indices_for_schema"]


FloatArray = NDArray[np.floating]


@dataclass(frozen=True, slots=True)
class NormalizationIndices:
    """Semantic keypoint indices needed for normalization."""

    anchor: int
    left_shoulder: int
    right_shoulder: int
    left_eye: int | None = None
    right_eye: int | None = None


_SCHEMA_INDICES: dict[str, NormalizationIndices] = {
    "mediapipe_holistic_balanced": NormalizationIndices(
        anchor=78,
        left_shoulder=0,
        right_shoulder=1,
        left_eye=74,
        right_eye=76,
    ),
    "mmpose_wholebody_balanced": NormalizationIndices(
        anchor=78,
        left_shoulder=0,
        right_shoulder=1,
        left_eye=74,
        right_eye=76,
    ),
    "mediapipe_holistic_minimal": NormalizationIndices(
        anchor=0,
        left_shoulder=5,
        right_shoulder=6,
        left_eye=1,
        right_eye=2,
    ),
    "mmpose_wholebody_minimal": NormalizationIndices(
        anchor=0,
        left_shoulder=5,
        right_shoulder=6,
        left_eye=1,
        right_eye=2,
    ),
    "mediapipe_holistic_full": NormalizationIndices(
        anchor=76,
        left_shoulder=11,
        right_shoulder=12,
        left_eye=2,
        right_eye=5,
    ),
    "mmpose_wholebody_full": NormalizationIndices(
        anchor=0,
        left_shoulder=5,
        right_shoulder=6,
        left_eye=1,
        right_eye=2,
    ),
}


def indices_for_schema(schema_name: str) -> NormalizationIndices:
    """Return default normalization indices for a known schema."""
    try:
        return _SCHEMA_INDICES[schema_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown schema {schema_name!r}; pass indices explicitly or use one of "
            f"{sorted(_SCHEMA_INDICES)!r}"
        ) from exc


def normalize_keypoints(
    keypoints: FloatArray,
    *,
    schema_name: str | None = None,
    indices: NormalizationIndices | None = None,
    fallback_scale: float = 1.0,
    eps: float = 1e-6,
) -> FloatArray:
    """Anchor at nose-tip and scale by shoulders, eyes, then fallback.

    The first two coordinate dimensions are normalized. Additional channels
    such as MediaPipe ``z`` are translated/scaled by the same per-frame
    scalar so 3D tensors keep a coherent coordinate frame.
    """
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"keypoints must have shape (T, K, D), got {arr.shape}")
    if arr.shape[2] < 2:
        raise ValueError(f"coordinate dimension D must be at least 2, got {arr.shape[2]}")
    if fallback_scale <= 0 or not np.isfinite(fallback_scale):
        raise ValueError("fallback_scale must be positive and finite")
    norm_indices = indices or indices_for_schema(str(schema_name))
    _validate_indices(norm_indices, arr.shape[1])

    out = arr.copy()
    anchor = out[:, norm_indices.anchor : norm_indices.anchor + 1, :]
    out = out - anchor

    scales = _frame_scales(out, norm_indices, fallback_scale=fallback_scale, eps=eps)
    out = out / scales[:, None, None]
    return out.astype(np.float32, copy=False)


def _frame_scales(
    anchored: FloatArray,
    indices: NormalizationIndices,
    *,
    fallback_scale: float,
    eps: float,
) -> np.ndarray:
    shoulder_scale = _pair_distance(anchored, indices.left_shoulder, indices.right_shoulder)
    scale = shoulder_scale

    if indices.left_eye is not None and indices.right_eye is not None:
        eye_scale = _pair_distance(anchored, indices.left_eye, indices.right_eye)
        scale = np.where(_valid_scale(scale, eps), scale, eye_scale)

    scale = np.where(_valid_scale(scale, eps), scale, float(fallback_scale))
    return scale.astype(np.float32, copy=False)


def _pair_distance(arr: FloatArray, left: int, right: int) -> np.ndarray:
    delta = arr[:, left, :2] - arr[:, right, :2]
    return np.linalg.norm(delta, axis=1)


def _valid_scale(scale: np.ndarray, eps: float) -> np.ndarray:
    return np.isfinite(scale) & (scale > eps)


def _validate_indices(indices: NormalizationIndices, n_keypoints: int) -> None:
    values = [
        indices.anchor,
        indices.left_shoulder,
        indices.right_shoulder,
        indices.left_eye,
        indices.right_eye,
    ]
    for value in values:
        if value is None:
            continue
        if value < 0 or value >= n_keypoints:
            raise ValueError(f"normalization index {value} is outside K={n_keypoints}")
