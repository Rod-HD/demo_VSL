from __future__ import annotations

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from vsl.extractors.normalize import NormalizationIndices, normalize_keypoints


@given(
    t=st.integers(min_value=1, max_value=8),
    offset_x=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    offset_y=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.5, max_value=20.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50)
def test_normalization_is_idempotent_and_preserves_relative_geometry(
    t: int, offset_x: float, offset_y: float, scale: float
) -> None:
    base = np.asarray(
        [
            [0.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, 2.0],
            [2.0, 2.0],
        ],
        dtype=np.float32,
    )
    keypoints = np.tile(base[None, :, :], (t, 1, 1))
    keypoints = keypoints * np.float32(scale)
    keypoints[:, :, 0] += np.float32(offset_x)
    keypoints[:, :, 1] += np.float32(offset_y)
    assume(np.isfinite(keypoints).all())
    indices = NormalizationIndices(anchor=0, left_shoulder=1, right_shoulder=2)

    once = normalize_keypoints(keypoints, indices=indices)
    twice = normalize_keypoints(once, indices=indices)

    assert np.allclose(once, twice, atol=1e-5)
    before_ratio = np.linalg.norm(keypoints[:, 3, :2] - keypoints[:, 0, :2], axis=1) / np.linalg.norm(
        keypoints[:, 1, :2] - keypoints[:, 2, :2], axis=1
    )
    after_ratio = np.linalg.norm(once[:, 3, :2] - once[:, 0, :2], axis=1) / np.linalg.norm(
        once[:, 1, :2] - once[:, 2, :2], axis=1
    )
    assert np.allclose(before_ratio, after_ratio, atol=1e-5)
