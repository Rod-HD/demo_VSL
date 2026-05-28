from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.augmentation import BoneEdge, BoneLengthPerturbation
from vsl.extractors import KeypointSequence


def _sequence(length: float) -> KeypointSequence:
    keypoints = np.asarray([[[0.0, 0.0], [length, 0.0]]], dtype=np.float32)
    return KeypointSequence(
        keypoints=keypoints,
        confidence=np.ones((1, 2), dtype=np.float32),
        timestamps=np.asarray([0.0], dtype=np.float64),
        fps=30.0,
        source_video="Dataset/Video/Nam/D0001N.mp4",
        extractor_name="mock",
        extractor_version="0.1",
        schema_name="mock_schema",
    )


@given(
    length=st.floats(min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False),
    band=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=2**16),
)
@settings(max_examples=100)
def test_bone_length_perturbation_stays_within_configured_band(
    length: float, band: float, seed: int
) -> None:
    seq = _sequence(length)
    transform = BoneLengthPerturbation(
        percent_band=band,
        face_percent_band=band,
        bone_table=(BoneEdge(0, 1, "body"),),
    )

    augmented = transform(seq, np.random.default_rng(seed))

    new_length = float(np.linalg.norm(augmented.keypoints[0, 1] - augmented.keypoints[0, 0]))
    assert length * (1.0 - band) - 1e-5 <= new_length <= length * (1.0 + band) + 1e-5
