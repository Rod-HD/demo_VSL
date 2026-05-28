from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.extractors import KeypointExtractor, KeypointSequence


class MockExtractor(KeypointExtractor):
    def __init__(self, *, t: int, k: int, d: int) -> None:
        self._t = t
        self._k = k
        self._d = d

    def extract(self, video_path: Path) -> KeypointSequence:
        return KeypointSequence(
            keypoints=np.zeros((self._t, self._k, self._d), dtype=np.float32),
            confidence=np.ones((self._t, self._k), dtype=np.float32),
            timestamps=np.arange(self._t, dtype=np.float64) / 30.0,
            fps=30.0,
            source_video=str(video_path),
            extractor_name="mock",
            extractor_version="0.1",
            schema_name="mock_schema",
        )

    @property
    def schema_name(self) -> str:
        return "mock_schema"

    @property
    def schema_dim(self) -> tuple[int, int]:
        return (self._k, self._d)

    @property
    def version(self) -> str:
        return "0.1"


@given(
    t=st.integers(min_value=1, max_value=40),
    k=st.integers(min_value=1, max_value=160),
    d=st.integers(min_value=2, max_value=4),
)
@settings(max_examples=50)
def test_extractor_output_schema_and_confidence_alignment(t: int, k: int, d: int) -> None:
    extractor = MockExtractor(t=t, k=k, d=d)

    seq = extractor.extract(Path("Dataset/Video/Nam/D0001N.mp4"))

    assert seq.keypoints.shape == (t, k, d)
    assert seq.confidence.shape == (t, k)
    assert seq.timestamps.shape == (t,)
    assert seq.schema_dim == (k, d)
    assert seq.keypoints.shape[2] >= 2


@given(
    t=st.integers(min_value=1, max_value=10),
    k=st.integers(min_value=1, max_value=10),
)
@settings(max_examples=20)
def test_extractor_contract_rejects_confidence_misalignment(t: int, k: int) -> None:
    with pytest.raises(ValueError, match="confidence"):
        KeypointSequence(
            keypoints=np.zeros((t, k, 2), dtype=np.float32),
            confidence=np.ones((t, k + 1), dtype=np.float32),
            timestamps=np.arange(t, dtype=np.float64),
            fps=30.0,
            source_video="Dataset/Video/Nam/D0001N.mp4",
            extractor_name="mock",
            extractor_version="0.1",
            schema_name="mock_schema",
        )
