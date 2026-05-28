"""Label-preserving keypoint augmentation transforms.

Validates: Requirements 4.1, 4.2, 4.4.
Design: Component 4 Augmentation Pipeline - Transform implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from vsl.augmentation.base import Transform, clone_sequence
from vsl.augmentation.bone_topology import BoneEdge, get_bone_table
from vsl.extractors.base import KeypointSequence

__all__ = [
    "BoneLengthPerturbation",
    "GaussianCoordNoise",
    "SpeedScaling",
    "TemporalJitter",
    "build_transform",
]


@dataclass(frozen=True, slots=True)
class GaussianCoordNoise(Transform):
    """Add zero-mean Gaussian noise to finite coordinate values."""

    std: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.std) or self.std < 0:
            raise ValueError("std must be a finite non-negative number")

    def __call__(self, seq: KeypointSequence, rng: np.random.Generator) -> KeypointSequence:
        keypoints = seq.keypoints.copy()
        if self.std > 0:
            noise = rng.normal(0.0, self.std, size=keypoints.shape).astype(np.float32)
            finite = np.isfinite(keypoints)
            keypoints[finite] = keypoints[finite] + noise[finite]
        return clone_sequence(seq, keypoints=keypoints)

    def params_dict(self) -> dict[str, Any]:
        return {"std": float(self.std)}

    def name(self) -> str:
        return "gaussian_coord_noise"


@dataclass(frozen=True, slots=True)
class TemporalJitter(Transform):
    """Drop or duplicate frames while bounding total temporal length drift."""

    drop_prob: float
    dup_prob: float
    max_change_ratio: float

    def __post_init__(self) -> None:
        for name, value in (
            ("drop_prob", self.drop_prob),
            ("dup_prob", self.dup_prob),
            ("max_change_ratio", self.max_change_ratio),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.drop_prob > 1 or self.dup_prob > 1:
            raise ValueError("drop_prob and dup_prob must be <= 1")

    def __call__(self, seq: KeypointSequence, rng: np.random.Generator) -> KeypointSequence:
        t_frames = seq.frame_count
        max_delta = int(np.floor(t_frames * self.max_change_ratio))
        min_len = max(1, t_frames - max_delta)
        max_len = max(1, t_frames + max_delta)

        indices: list[int] = []
        for idx in range(t_frames):
            if rng.random() >= self.drop_prob:
                indices.append(idx)
            if rng.random() < self.dup_prob:
                indices.append(idx)
        if not indices:
            indices = [int(rng.integers(0, t_frames))]

        if len(indices) > max_len:
            selected = np.sort(rng.choice(len(indices), size=max_len, replace=False))
            indices = [indices[int(i)] for i in selected]
        while len(indices) < min_len:
            insert_at = int(rng.integers(0, len(indices)))
            indices.insert(insert_at, indices[insert_at])

        idx_array = np.asarray(indices, dtype=np.int64)
        return clone_sequence(
            seq,
            keypoints=seq.keypoints[idx_array].copy(),
            confidence=seq.confidence[idx_array].copy(),
            timestamps=_regular_timestamps(len(idx_array), seq.fps, start=float(seq.timestamps[0])),
        )

    def params_dict(self) -> dict[str, Any]:
        return {
            "drop_prob": float(self.drop_prob),
            "dup_prob": float(self.dup_prob),
            "max_change_ratio": float(self.max_change_ratio),
        }

    def name(self) -> str:
        return "temporal_jitter"


@dataclass(frozen=True, slots=True)
class SpeedScaling(Transform):
    """Uniformly resample a sequence along the time axis."""

    factor_range: tuple[float, float]

    def __post_init__(self) -> None:
        lo, hi = self.factor_range
        if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or hi <= 0 or lo > hi:
            raise ValueError("factor_range must be two positive finite numbers in ascending order")

    def __call__(self, seq: KeypointSequence, rng: np.random.Generator) -> KeypointSequence:
        factor = float(rng.uniform(self.factor_range[0], self.factor_range[1]))
        new_t = max(1, int(round(seq.frame_count / factor)))
        return _resample_sequence(seq, new_t)

    def params_dict(self) -> dict[str, Any]:
        return {"factor_range": [float(self.factor_range[0]), float(self.factor_range[1])]}

    def name(self) -> str:
        return "speed_scaling"


@dataclass(frozen=True, slots=True)
class BoneLengthPerturbation(Transform):
    """Perturb child joints along bone directions within a percentage band."""

    percent_band: float
    face_percent_band: float
    bone_table: tuple[BoneEdge, ...] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.percent_band) or self.percent_band < 0:
            raise ValueError("percent_band must be finite and non-negative")
        if not np.isfinite(self.face_percent_band) or self.face_percent_band < 0:
            raise ValueError("face_percent_band must be finite and non-negative")
        if self.bone_table is not None:
            object.__setattr__(self, "bone_table", tuple(self.bone_table))

    def __call__(self, seq: KeypointSequence, rng: np.random.Generator) -> KeypointSequence:
        edges = self.bone_table if self.bone_table is not None else get_bone_table(seq.schema_name)
        keypoints = seq.keypoints.copy()
        k_points = keypoints.shape[1]

        for edge in edges:
            if edge.parent >= k_points or edge.child >= k_points:
                continue
            band = self.face_percent_band if edge.region == "face" else self.percent_band
            if band == 0:
                continue
            for frame_idx in range(seq.frame_count):
                parent = keypoints[frame_idx, edge.parent]
                child = keypoints[frame_idx, edge.child]
                if not np.isfinite(parent).all() or not np.isfinite(child).all():
                    continue
                vector = child - parent
                length = float(np.linalg.norm(vector))
                if length <= 0:
                    continue
                scale = float(rng.uniform(1.0 - band, 1.0 + band))
                keypoints[frame_idx, edge.child] = parent + vector * np.float32(scale)

        return clone_sequence(seq, keypoints=keypoints)

    def params_dict(self) -> dict[str, Any]:
        return {
            "percent_band": float(self.percent_band),
            "face_percent_band": float(self.face_percent_band),
            "bone_count": None if self.bone_table is None else len(self.bone_table),
        }

    def name(self) -> str:
        return "bone_length_perturbation"


def build_transform(config: dict[str, Any]) -> Transform:
    """Build a transform from a config mapping with a ``name`` field."""
    name = str(config.get("name", ""))
    if name == "gaussian_coord_noise":
        return GaussianCoordNoise(std=float(config.get("std", 0.0)))
    if name == "temporal_jitter":
        return TemporalJitter(
            drop_prob=float(config.get("drop_prob", 0.0)),
            dup_prob=float(config.get("dup_prob", 0.0)),
            max_change_ratio=float(config.get("max_change_ratio", 0.0)),
        )
    if name == "speed_scaling":
        factor_range = config.get("factor_range", [1.0, 1.0])
        if not isinstance(factor_range, Sequence) or len(factor_range) != 2:
            raise ValueError("speed_scaling.factor_range must contain exactly two values")
        return SpeedScaling(factor_range=(float(factor_range[0]), float(factor_range[1])))
    if name == "bone_length_perturbation":
        return BoneLengthPerturbation(
            percent_band=float(config.get("percent_band", 0.0)),
            face_percent_band=float(config.get("face_percent_band", config.get("percent_band", 0.0))),
        )
    raise ValueError(f"Unsupported augmentation transform {name!r}")


def _regular_timestamps(length: int, fps: float, *, start: float = 0.0) -> np.ndarray:
    return start + np.arange(length, dtype=np.float64) / float(fps)


def _resample_sequence(seq: KeypointSequence, new_t: int) -> KeypointSequence:
    old_t, k_points, coord_dim = seq.keypoints.shape
    if old_t == new_t:
        return clone_sequence(seq)
    if old_t == 1:
        keypoints = np.repeat(seq.keypoints, new_t, axis=0)
        confidence = np.repeat(seq.confidence, new_t, axis=0)
        return clone_sequence(
            seq,
            keypoints=keypoints,
            confidence=confidence,
            timestamps=_regular_timestamps(new_t, seq.fps, start=float(seq.timestamps[0])),
        )

    old_x = np.linspace(0.0, 1.0, old_t)
    new_x = np.linspace(0.0, 1.0, new_t)
    keypoints = np.empty((new_t, k_points, coord_dim), dtype=np.float32)
    confidence = np.empty((new_t, k_points), dtype=np.float32)

    for keypoint_idx in range(k_points):
        for coord_idx in range(coord_dim):
            values = seq.keypoints[:, keypoint_idx, coord_idx]
            keypoints[:, keypoint_idx, coord_idx] = _interp_with_nans(old_x, values, new_x)
        confidence[:, keypoint_idx] = _interp_with_nans(old_x, seq.confidence[:, keypoint_idx], new_x)

    return clone_sequence(
        seq,
        keypoints=keypoints,
        confidence=confidence,
        timestamps=_regular_timestamps(new_t, seq.fps, start=float(seq.timestamps[0])),
    )


def _interp_with_nans(old_x: np.ndarray, values: np.ndarray, new_x: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if finite.sum() == 0:
        return np.full(new_x.shape, np.nan, dtype=np.float32)
    if finite.sum() == 1:
        return np.full(new_x.shape, float(values[finite][0]), dtype=np.float32)
    return np.interp(new_x, old_x[finite], values[finite]).astype(np.float32)
