from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vsl.extractors.mediapipe_holistic import MediaPipeHolisticExtractor


def _landmark(i: int) -> SimpleNamespace:
    return SimpleNamespace(
        x=i / 1000.0,
        y=(i + 1) / 1000.0,
        z=(i + 2) / 1000.0,
        visibility=0.75,
        presence=0.9,
    )


def _result() -> SimpleNamespace:
    return SimpleNamespace(
        pose_landmarks=SimpleNamespace(landmark=[_landmark(i) for i in range(33)]),
        left_hand_landmarks=SimpleNamespace(landmark=[_landmark(i) for i in range(21)]),
        right_hand_landmarks=SimpleNamespace(landmark=[_landmark(i) for i in range(21)]),
        face_landmarks=SimpleNamespace(landmark=[_landmark(i) for i in range(468)]),
    )


@pytest.mark.parametrize(
    ("schema_name", "expected_shape"),
    [
        ("mediapipe_holistic_balanced", (80, 3)),
        ("mediapipe_holistic_minimal", (63, 3)),
        ("mediapipe_holistic_full", (543, 3)),
    ],
)
def test_frame_from_result_matches_schema(schema_name: str, expected_shape: tuple[int, int]) -> None:
    extractor = MediaPipeHolisticExtractor(schema_name=schema_name)

    keypoints, confidence = extractor.frame_from_result(_result())

    assert keypoints.shape == expected_shape
    assert confidence.shape == (expected_shape[0],)
    assert keypoints.dtype == np.float32
    assert confidence.dtype == np.float32
    assert np.isfinite(keypoints).all()


def test_missing_landmark_region_is_nan_with_zero_confidence() -> None:
    extractor = MediaPipeHolisticExtractor(schema_name="mediapipe_holistic_minimal")
    result = _result()
    result.left_hand_landmarks = None

    keypoints, confidence = extractor.frame_from_result(result)

    left_hand_start = 11
    left_hand_end = left_hand_start + 21
    assert np.isnan(keypoints[left_hand_start:left_hand_end]).all()
    assert np.all(confidence[left_hand_start:left_hand_end] == 0.0)


def test_unknown_schema_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown MediaPipe schema"):
        MediaPipeHolisticExtractor(schema_name="does_not_exist")
