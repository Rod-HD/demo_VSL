from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vsl.common.paths import PROJECT_ROOT
from vsl.extractors import KeypointSequence
from vsl.extractors.benchmark import (
    compute_detection_rate,
    compute_mean_confidence,
    compute_temporal_jitter,
    quality_row,
    write_benchmark_report,
)


@pytest.fixture
def project_tmp_path():
    root = PROJECT_ROOT / "runs" / "_test_extraction_benchmark"
    if root.exists():
        import shutil

        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    yield root
    if root.exists():
        import shutil

        shutil.rmtree(root, ignore_errors=True)


def _sequence() -> KeypointSequence:
    keypoints = np.asarray(
        [
            [[0.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [np.nan, np.nan]],
            [[0.0, 2.0], [3.0, 0.0]],
        ],
        dtype=np.float32,
    )
    return KeypointSequence(
        keypoints=keypoints,
        confidence=np.asarray([[1.0, 0.5], [0.8, 0.0], [1.0, 0.6]], dtype=np.float32),
        timestamps=np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        fps=1.0,
        source_video="Dataset/Video/Nam/D0001N.mp4",
        extractor_name="mock",
        extractor_version="0.1",
        schema_name="mock_schema",
    )


def test_quality_metrics_handle_missing_keypoints() -> None:
    seq = _sequence()

    assert compute_detection_rate(seq) == 5 / 6
    assert compute_mean_confidence(seq) == np.float32([1.0, 0.5, 0.8, 0.0, 1.0, 0.6]).mean()
    assert compute_temporal_jitter(seq) > 0.0


def test_quality_row_contains_sequence_metadata() -> None:
    row = quality_row(sample_id="sample_001", sequence=_sequence(), wall_clock_extraction_seconds=1.25)

    assert row.sample_id == "sample_001"
    assert row.extractor_name == "mock"
    assert row.schema_name == "mock_schema"
    assert row.frame_count == 3
    assert row.keypoint_count == 2
    assert row.coordinate_dim == 2
    assert row.wall_clock_extraction_seconds == 1.25


def test_write_benchmark_report(project_tmp_path) -> None:
    row = quality_row(sample_id="sample_001", sequence=_sequence(), wall_clock_extraction_seconds=1.25)
    path = write_benchmark_report([row], project_tmp_path / "extraction_benchmark.csv")

    assert path.is_file()
    assert path.resolve().is_relative_to(PROJECT_ROOT)
    df = pd.read_csv(path)
    assert list(df["sample_id"]) == ["sample_001"]
    assert list(df["extractor_name"]) == ["mock"]
