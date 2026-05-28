from __future__ import annotations

import json

import numpy as np

from vsl.augmentation import (
    BoneEdge,
    BoneLengthPerturbation,
    GaussianCoordNoise,
    SpeedScaling,
    TemporalJitter,
    available_schemas,
    get_bone_table,
    write_augmented_sequence,
)
from vsl.common.paths import PROJECT_ROOT
from vsl.extractors import KeypointSequence


def _sequence(t: int = 6, k: int = 5, d: int = 3) -> KeypointSequence:
    keypoints = np.zeros((t, k, d), dtype=np.float32)
    for frame_idx in range(t):
        keypoints[frame_idx, :, 0] = np.arange(k, dtype=np.float32)
        keypoints[frame_idx, :, 1] = float(frame_idx)
    return KeypointSequence(
        keypoints=keypoints,
        confidence=np.ones((t, k), dtype=np.float32),
        timestamps=np.arange(t, dtype=np.float64) / 30.0,
        fps=30.0,
        source_video="Dataset/Video/Nam/D0001N.mp4",
        extractor_name="mock",
        extractor_version="0.1",
        schema_name="mediapipe_holistic_balanced",
    )


def test_transform_constructors_and_shapes() -> None:
    seq = _sequence()
    rng = np.random.default_rng(123)

    noisy = GaussianCoordNoise(std=0.01)(seq, rng)
    jittered = TemporalJitter(drop_prob=0.25, dup_prob=0.25, max_change_ratio=0.25)(seq, rng)
    sped = SpeedScaling(factor_range=(0.8, 1.2))(seq, rng)

    assert noisy.schema_dim == seq.schema_dim
    assert jittered.schema_dim == seq.schema_dim
    assert sped.schema_dim == seq.schema_dim
    assert abs(jittered.frame_count - seq.frame_count) / seq.frame_count <= 0.25


def test_bone_tables_are_available_for_all_configured_schemas() -> None:
    expected = {
        "mediapipe_holistic_full",
        "mediapipe_holistic_balanced",
        "mediapipe_holistic_minimal",
        "mmpose_wholebody_full",
        "mmpose_wholebody_balanced",
        "mmpose_wholebody_minimal",
    }

    assert set(available_schemas()) == expected
    assert all(get_bone_table(schema) for schema in expected)


def test_write_augmented_sequence_records_sidecar() -> None:
    seq = _sequence()
    transform = BoneLengthPerturbation(
        percent_band=0.05,
        face_percent_band=0.02,
        bone_table=(BoneEdge(0, 1, "body"),),
    )
    augmented = transform(seq, np.random.default_rng(5))
    root = PROJECT_ROOT / "runs" / "_pytest_augmented"

    artifact = write_augmented_sequence(
        augmented,
        original_sample_id="sample/1",
        augmented_index=1,
        backend="mock",
        transforms=[transform],
        seed=99,
        root=root,
    )

    sidecar = json.loads(artifact.sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["original_sample_id"] == "sample/1"
    assert sidecar["seed"] == 99
    assert sidecar["transforms"][0]["name"] == "bone_length_perturbation"
    assert artifact.npz_path.is_file()
