from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vsl.extractors import KeypointExtractor, KeypointSequence


def _sequence(**overrides: object) -> KeypointSequence:
    values: dict[str, object] = {
        "keypoints": np.zeros((4, 6, 3), dtype=np.float64),
        "confidence": np.ones((4, 6), dtype=np.float64),
        "timestamps": np.arange(4, dtype=np.float64) / 30.0,
        "fps": 30.0,
        "source_video": "Dataset/Video/Nam/D0001N.mp4",
        "extractor_name": "mock",
        "extractor_version": "0.1",
        "schema_name": "mock_schema",
    }
    values.update(overrides)
    return KeypointSequence(**values)  # type: ignore[arg-type]


def test_keypoint_sequence_accepts_valid_shape_and_coerces_dtypes() -> None:
    seq = _sequence()

    assert seq.frame_count == 4
    assert seq.schema_dim == (6, 3)
    assert seq.keypoints.dtype == np.float32
    assert seq.confidence.dtype == np.float32
    assert seq.timestamps.dtype == np.float64
    assert seq.fps == 30.0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("keypoints", np.zeros((4, 6), dtype=np.float32), "shape"),
        ("keypoints", np.zeros((4, 6, 1), dtype=np.float32), "at least 2"),
        ("confidence", np.ones((4, 5), dtype=np.float32), "confidence"),
        ("timestamps", np.arange(3, dtype=np.float64), "timestamps"),
        ("fps", 0.0, "positive finite"),
        ("source_video", "", "source_video"),
        ("extractor_name", "", "extractor_name"),
        ("extractor_version", "", "extractor_version"),
        ("schema_name", "", "schema_name"),
    ],
)
def test_keypoint_sequence_rejects_invalid_contract(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _sequence(**{field: value})


def test_keypoint_extractor_contract_can_be_implemented() -> None:
    class MockExtractor(KeypointExtractor):
        def extract(self, video_path: Path) -> KeypointSequence:
            return _sequence(source_video=str(video_path))

        @property
        def schema_name(self) -> str:
            return "mock_schema"

        @property
        def schema_dim(self) -> tuple[int, int]:
            return (6, 3)

        @property
        def version(self) -> str:
            return "0.1"

    extractor = MockExtractor()
    seq = extractor.extract(Path("Dataset/Video/Nam/D0001N.mp4"))

    assert extractor.schema_name == "mock_schema"
    assert extractor.schema_dim == (6, 3)
    assert extractor.version == "0.1"
    assert seq.source_video == "Dataset\\Video\\Nam\\D0001N.mp4"
