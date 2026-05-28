from __future__ import annotations

import numpy as np
import pytest

from vsl.extractors.normalize import NormalizationIndices, indices_for_schema, normalize_keypoints


def test_normalize_keypoints_anchors_and_scales_by_shoulders() -> None:
    keypoints = np.zeros((1, 4, 2), dtype=np.float32)
    keypoints[0, 0] = [10.0, 10.0]  # anchor
    keypoints[0, 1] = [8.0, 10.0]  # left shoulder
    keypoints[0, 2] = [12.0, 10.0]  # right shoulder
    keypoints[0, 3] = [10.0, 14.0]
    indices = NormalizationIndices(anchor=0, left_shoulder=1, right_shoulder=2)

    normalized = normalize_keypoints(keypoints, indices=indices)

    assert np.allclose(normalized[0, 0], [0.0, 0.0])
    assert np.allclose(normalized[0, 1], [-0.5, 0.0])
    assert np.allclose(normalized[0, 2], [0.5, 0.0])
    assert np.allclose(normalized[0, 3], [0.0, 1.0])


def test_normalize_keypoints_falls_back_to_eye_distance() -> None:
    keypoints = np.zeros((1, 5, 2), dtype=np.float32)
    keypoints[0, 0] = [10.0, 10.0]
    keypoints[0, 1] = [9.0, 9.0]
    keypoints[0, 2] = [9.0, 9.0]  # zero shoulder distance
    keypoints[0, 3] = [8.0, 10.0]
    keypoints[0, 4] = [12.0, 10.0]
    indices = NormalizationIndices(anchor=0, left_shoulder=1, right_shoulder=2, left_eye=3, right_eye=4)

    normalized = normalize_keypoints(keypoints, indices=indices)

    assert np.allclose(normalized[0, 3], [-0.5, 0.0])
    assert np.allclose(normalized[0, 4], [0.5, 0.0])


def test_normalize_keypoints_is_idempotent_when_scale_is_already_one() -> None:
    keypoints = np.asarray(
        [[[0.0, 0.0], [-0.5, 0.0], [0.5, 0.0], [0.0, 1.0]]],
        dtype=np.float32,
    )
    indices = NormalizationIndices(anchor=0, left_shoulder=1, right_shoulder=2)

    once = normalize_keypoints(keypoints, indices=indices)
    twice = normalize_keypoints(once, indices=indices)

    assert np.allclose(once, twice)


def test_indices_for_schema_returns_known_defaults() -> None:
    assert indices_for_schema("mediapipe_holistic_balanced").anchor == 78
    assert indices_for_schema("mmpose_wholebody_full").left_shoulder == 5


def test_normalize_keypoints_validates_inputs() -> None:
    with pytest.raises(ValueError, match="shape"):
        normalize_keypoints(np.zeros((3, 2)), schema_name="mmpose_wholebody_full")

    with pytest.raises(ValueError, match="at least 2"):
        normalize_keypoints(np.zeros((3, 2, 1)), schema_name="mmpose_wholebody_full")

    with pytest.raises(ValueError, match="Unknown schema"):
        normalize_keypoints(np.zeros((3, 2, 2)), schema_name="unknown")

    with pytest.raises(ValueError, match="outside"):
        normalize_keypoints(
            np.zeros((3, 2, 2)),
            indices=NormalizationIndices(anchor=0, left_shoulder=1, right_shoulder=2),
        )
