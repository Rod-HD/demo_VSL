from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.augmentation import (
    BoneEdge,
    BoneLengthPerturbation,
    GaussianCoordNoise,
    SpeedScaling,
    TemporalJitter,
)
from vsl.extractors import KeypointSequence


def _sequence(t: int, k: int, d: int) -> KeypointSequence:
    keypoints = np.zeros((t, k, d), dtype=np.float32)
    keypoints[:, :, 0] = np.arange(k, dtype=np.float32)
    if d > 1:
        keypoints[:, :, 1] = np.arange(t, dtype=np.float32)[:, None]
    return KeypointSequence(
        keypoints=keypoints,
        confidence=np.ones((t, k), dtype=np.float32),
        timestamps=np.arange(t, dtype=np.float64) / 30.0,
        fps=30.0,
        source_video="Dataset/Video/Nam/D0001N.mp4",
        extractor_name="mock",
        extractor_version="0.1",
        schema_name="mock_schema",
    )


@given(
    t=st.integers(min_value=2, max_value=20),
    k=st.integers(min_value=2, max_value=12),
    d=st.integers(min_value=2, max_value=4),
    seed=st.integers(min_value=0, max_value=2**16),
)
@settings(max_examples=100)
def test_augmentation_preserves_label_and_keypoint_dimensions(
    t: int, k: int, d: int, seed: int
) -> None:
    label_class_idx = 12
    seq = _sequence(t, k, d)
    transforms = [
        GaussianCoordNoise(std=0.01),
        TemporalJitter(drop_prob=0.05, dup_prob=0.05, max_change_ratio=0.25),
        SpeedScaling(factor_range=(0.8, 1.2)),
        BoneLengthPerturbation(
            percent_band=0.05,
            face_percent_band=0.02,
            bone_table=(BoneEdge(0, 1, "body"),),
        ),
    ]

    current = seq
    rng = np.random.default_rng(seed)
    for transform in transforms:
        current = transform(current, rng)
        assert label_class_idx == 12
        assert current.keypoints.shape[1:] == (k, d)
        assert current.confidence.shape == current.keypoints.shape[:2]
        assert current.timestamps.shape == (current.frame_count,)
