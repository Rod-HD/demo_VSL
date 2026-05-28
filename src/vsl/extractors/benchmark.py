"""Quality metrics for keypoint extraction benchmark runs.

Validates: Requirements 3.4, 3.6.
Design: Component 3 - Quality and benchmark report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.extractors.base import KeypointSequence

__all__ = [
    "ExtractionQualityRow",
    "compute_detection_rate",
    "compute_mean_confidence",
    "compute_temporal_jitter",
    "quality_row",
    "write_benchmark_report",
]


@dataclass(frozen=True, slots=True)
class ExtractionQualityRow:
    """One row in ``data/reports/extraction_benchmark.csv``."""

    sample_id: str
    extractor_name: str
    schema_name: str
    frame_count: int
    keypoint_count: int
    coordinate_dim: int
    detection_rate: float
    mean_confidence: float
    temporal_jitter: float
    wall_clock_extraction_seconds: float
    source_video: str


def compute_detection_rate(sequence: KeypointSequence) -> float:
    """Return fraction of frame/keypoint pairs with finite x/y coordinates."""
    xy = sequence.keypoints[..., :2]
    detected = np.isfinite(xy).all(axis=2)
    return float(detected.mean()) if detected.size else 0.0


def compute_mean_confidence(sequence: KeypointSequence) -> float:
    """Return mean finite confidence value."""
    finite = sequence.confidence[np.isfinite(sequence.confidence)]
    return float(finite.mean()) if finite.size else 0.0


def compute_temporal_jitter(sequence: KeypointSequence) -> float:
    """Return mean frame-to-frame keypoint displacement over finite pairs."""
    xy = sequence.keypoints[..., :2]
    if xy.shape[0] < 2:
        return 0.0
    prev = xy[:-1]
    curr = xy[1:]
    finite_pair = np.isfinite(prev).all(axis=2) & np.isfinite(curr).all(axis=2)
    if not finite_pair.any():
        return 0.0
    displacement = np.linalg.norm(curr - prev, axis=2)
    return float(displacement[finite_pair].mean())


def quality_row(
    *,
    sample_id: str,
    sequence: KeypointSequence,
    wall_clock_extraction_seconds: float,
) -> ExtractionQualityRow:
    """Build one benchmark report row for a sequence."""
    k, d = sequence.schema_dim
    return ExtractionQualityRow(
        sample_id=sample_id,
        extractor_name=sequence.extractor_name,
        schema_name=sequence.schema_name,
        frame_count=sequence.frame_count,
        keypoint_count=k,
        coordinate_dim=d,
        detection_rate=compute_detection_rate(sequence),
        mean_confidence=compute_mean_confidence(sequence),
        temporal_jitter=compute_temporal_jitter(sequence),
        wall_clock_extraction_seconds=float(wall_clock_extraction_seconds),
        source_video=sequence.source_video,
    )


def write_benchmark_report(
    rows: Iterable[ExtractionQualityRow],
    path: str | Path = PROJECT_ROOT / "data" / "reports" / "extraction_benchmark.csv",
) -> Path:
    """Write quality rows to CSV and return the resolved path."""
    target = assert_under_root(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(row) for row in rows])
    if df.empty:
        df = pd.DataFrame(columns=list(ExtractionQualityRow.__dataclass_fields__.keys()))
    df.to_csv(target, index=False, encoding="utf-8")
    return target
