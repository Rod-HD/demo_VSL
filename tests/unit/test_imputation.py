from __future__ import annotations

import numpy as np
import pytest

from vsl.extractors.imputation import impute_keypoints, linear_interp


def test_impute_keypoints_fills_short_gap_and_reports_fraction() -> None:
    keypoints = np.arange(6 * 2 * 2, dtype=np.float32).reshape(6, 2, 2)
    keypoints[2:4, 1, 0] = np.nan

    result = impute_keypoints(keypoints, max_gap_frames=2)

    assert np.isfinite(result.keypoints[2:4, 1, 0]).all()
    assert result.filled_mask[2:4, 1, 0].all()
    assert result.imputation_fraction == pytest.approx(2 / keypoints.size)
    assert result.imputation_failed is False


def test_impute_keypoints_leaves_over_budget_gap_as_nan() -> None:
    keypoints = np.arange(7 * 1 * 2, dtype=np.float32).reshape(7, 1, 2)
    keypoints[2:5, 0, 1] = np.nan

    result = impute_keypoints(keypoints, max_gap_frames=2)

    assert np.isnan(result.keypoints[2:5, 0, 1]).all()
    assert not result.filled_mask[2:5, 0, 1].any()
    assert result.imputation_fraction == 0.0
    assert result.imputation_failed is True


def test_impute_keypoints_leaves_edge_gap_as_nan() -> None:
    keypoints = np.arange(5 * 1 * 2, dtype=np.float32).reshape(5, 1, 2)
    keypoints[:2, 0, 0] = np.nan

    result = impute_keypoints(keypoints, max_gap_frames=2)

    assert np.isnan(result.keypoints[:2, 0, 0]).all()
    assert result.imputation_failed is True


def test_linear_interp_fills_requested_mask_only() -> None:
    series = np.asarray([0.0, np.nan, 2.0, np.nan, 4.0], dtype=np.float32)
    mask = np.asarray([False, True, False, False, False])

    filled = linear_interp(series, mask)

    assert filled[1] == pytest.approx(1.0)
    assert np.isnan(filled[3])


def test_impute_keypoints_validates_shape_and_gap_budget() -> None:
    with pytest.raises(ValueError, match="shape"):
        impute_keypoints(np.zeros((3, 2), dtype=np.float32), max_gap_frames=1)

    with pytest.raises(ValueError, match="non-negative"):
        impute_keypoints(np.zeros((3, 2, 2), dtype=np.float32), max_gap_frames=-1)
