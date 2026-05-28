from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.extractors.imputation import impute_keypoints


@given(
    t=st.integers(min_value=8, max_value=20),
    start=st.integers(min_value=2, max_value=6),
    short_len=st.integers(min_value=1, max_value=3),
    long_extra=st.integers(min_value=1, max_value=3),
)
@settings(max_examples=40, deadline=None)
def test_imputation_fills_budgeted_gaps_and_preserves_over_budget_gaps(
    t: int, start: int, short_len: int, long_extra: int
) -> None:
    max_gap = 3
    short_stop = min(start + short_len, t - 3)
    long_start = short_stop + 1
    long_len = max_gap + long_extra
    if long_start + long_len >= t:
        return

    keypoints = np.linspace(0.0, 1.0, t * 2 * 2, dtype=np.float32).reshape(t, 2, 2)
    keypoints[short_stop - short_len : short_stop, 0, 0] = np.nan
    keypoints[long_start : long_start + long_len, 1, 1] = np.nan

    result = impute_keypoints(keypoints, max_gap_frames=max_gap)

    short_slice = slice(short_stop - short_len, short_stop)
    long_slice = slice(long_start, long_start + long_len)
    assert np.isfinite(result.keypoints[short_slice, 0, 0]).all()
    assert np.isnan(result.keypoints[long_slice, 1, 1]).all()
    assert result.filled_mask.sum() == short_len
    assert result.imputation_fraction == float(short_len / keypoints.size)
    assert result.imputation_failed is True
