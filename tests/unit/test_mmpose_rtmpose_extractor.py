from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vsl.extractors.mmpose_rtmpose import MMPoseRTMPoseExtractor


@pytest.mark.parametrize(
    ("schema_name", "expected_shape"),
    [
        ("mmpose_wholebody_balanced", (80, 2)),
        ("mmpose_wholebody_minimal", (63, 2)),
        ("mmpose_wholebody_full", (133, 2)),
    ],
)
def test_frame_from_wholebody_matches_schema(
    schema_name: str, expected_shape: tuple[int, int]
) -> None:
    extractor = MMPoseRTMPoseExtractor(schema_name=schema_name)
    keypoints = np.arange(133 * 2, dtype=np.float32).reshape(133, 2)
    scores = np.linspace(0.0, 1.0, 133, dtype=np.float32)

    selected_keypoints, selected_scores = extractor.frame_from_wholebody(keypoints, scores)

    assert selected_keypoints.shape == expected_shape
    assert selected_scores.shape == (expected_shape[0],)
    assert selected_keypoints.dtype == np.float32
    assert selected_scores.dtype == np.float32
    assert np.isfinite(selected_keypoints).all()


def test_missing_pose_result_is_nan_with_zero_confidence() -> None:
    extractor = MMPoseRTMPoseExtractor(schema_name="mmpose_wholebody_balanced")

    keypoints, scores = extractor.frame_from_wholebody(None, None)

    assert keypoints.shape == (80, 2)
    assert np.isnan(keypoints).all()
    assert np.all(scores == 0.0)


def test_frame_from_pose_results_chooses_highest_scoring_instance() -> None:
    extractor = MMPoseRTMPoseExtractor(schema_name="mmpose_wholebody_minimal")
    low = np.zeros((133, 2), dtype=np.float32)
    high = np.ones((133, 2), dtype=np.float32)
    result = SimpleNamespace(
        pred_instances=SimpleNamespace(
            keypoints=np.stack([low, high], axis=0),
            keypoint_scores=np.stack(
                [
                    np.full((133,), 0.1, dtype=np.float32),
                    np.full((133,), 0.9, dtype=np.float32),
                ],
                axis=0,
            ),
        )
    )

    keypoints, scores = extractor.frame_from_pose_results([result])

    assert np.all(keypoints == 1.0)
    assert np.all(scores == pytest.approx(0.9))


def test_detect_person_bboxes_filters_label_and_score() -> None:
    extractor = MMPoseRTMPoseExtractor(schema_name="mmpose_wholebody_balanced")
    detection_result = SimpleNamespace(
        pred_instances=SimpleNamespace(
            bboxes=np.asarray([[0, 0, 10, 10], [1, 1, 11, 11], [2, 2, 12, 12]]),
            scores=np.asarray([0.9, 0.2, 0.95]),
            labels=np.asarray([0, 0, 2]),
        )
    )

    bboxes = extractor._detect_person_bboxes(detection_result, threshold=0.3)

    assert bboxes.shape == (1, 4)
    assert np.all(bboxes[0] == np.asarray([0, 0, 10, 10], dtype=np.float32))


def test_unknown_schema_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown MMPose schema"):
        MMPoseRTMPoseExtractor(schema_name="does_not_exist")
