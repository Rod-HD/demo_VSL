"""Keypoint extraction backends and shared contracts."""

from vsl.extractors.base import KeypointExtractor, KeypointSequence
from vsl.extractors.benchmark import (
    ExtractionQualityRow,
    compute_detection_rate,
    compute_mean_confidence,
    compute_temporal_jitter,
    quality_row,
    write_benchmark_report,
)
from vsl.extractors.imputation import ImputationResult, impute_keypoints
from vsl.extractors.mediapipe_holistic import MediaPipeHolisticExtractor
from vsl.extractors.mmpose_rtmpose import MMPoseRTMPoseExtractor
from vsl.extractors.normalize import NormalizationIndices, indices_for_schema, normalize_keypoints
from vsl.extractors.storage import load_keypoint_sequence, save_keypoint_sequence

__all__ = [
    "ExtractionQualityRow",
    "ImputationResult",
    "KeypointExtractor",
    "KeypointSequence",
    "MediaPipeHolisticExtractor",
    "MMPoseRTMPoseExtractor",
    "NormalizationIndices",
    "compute_detection_rate",
    "compute_mean_confidence",
    "compute_temporal_jitter",
    "indices_for_schema",
    "impute_keypoints",
    "load_keypoint_sequence",
    "normalize_keypoints",
    "quality_row",
    "save_keypoint_sequence",
    "write_benchmark_report",
]
