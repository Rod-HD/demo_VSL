"""Temporal imputation for missing keypoint coordinates.

Validates: Requirements 3.5, 13.1.
Design: Component 3 - Imputation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["ImputationResult", "cubic_spline_interp", "linear_interp", "impute_keypoints"]


FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class ImputationResult:
    """Result of keypoint temporal imputation."""

    keypoints: FloatArray
    imputation_fraction: float
    imputation_failed: bool
    filled_mask: BoolArray


def impute_keypoints(keypoints: FloatArray, *, max_gap_frames: int) -> ImputationResult:
    """Fill NaN coordinate gaps up to ``max_gap_frames`` along time.

    Each coordinate series ``(T,)`` is processed independently. Contiguous
    NaN runs longer than ``max_gap_frames`` are left as NaN and set
    ``imputation_failed=True``. Shorter runs are filled with a natural cubic
    spline when SciPy is available and at least three valid points exist;
    otherwise linear interpolation is used.
    """
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"keypoints must have shape (T, K, D), got {arr.shape}")
    if max_gap_frames < 0:
        raise ValueError("max_gap_frames must be non-negative")

    out = arr.copy()
    original_nan = np.isnan(out)
    filled_mask = np.zeros_like(original_nan, dtype=bool)
    imputation_failed = False

    _, n_keypoints, coord_dim = out.shape
    for keypoint_idx in range(n_keypoints):
        for coord_idx in range(coord_dim):
            series = out[:, keypoint_idx, coord_idx]
            filled, filled_series_mask, had_over_budget_gap = _impute_series(
                series,
                max_gap_frames=max_gap_frames,
            )
            out[:, keypoint_idx, coord_idx] = filled
            filled_mask[:, keypoint_idx, coord_idx] = filled_series_mask
            imputation_failed = imputation_failed or had_over_budget_gap

    total_values = int(original_nan.size)
    imputation_fraction = float(filled_mask.sum() / total_values) if total_values else 0.0
    return ImputationResult(
        keypoints=out,
        imputation_fraction=imputation_fraction,
        imputation_failed=imputation_failed,
        filled_mask=filled_mask,
    )


def cubic_spline_interp(series: FloatArray, missing_mask: BoolArray) -> FloatArray:
    """Fill selected missing values using natural cubic spline interpolation."""
    y = np.asarray(series, dtype=np.float32)
    mask = np.asarray(missing_mask, dtype=bool)
    valid = np.isfinite(y)
    if valid.sum() < 3:
        return linear_interp(y, mask)
    try:
        from scipy.interpolate import CubicSpline
    except ImportError:
        return linear_interp(y, mask)

    x_valid = np.flatnonzero(valid).astype(np.float64)
    y_valid = y[valid].astype(np.float64)
    spline = CubicSpline(x_valid, y_valid, bc_type="natural", extrapolate=False)
    out = y.copy()
    x_missing = np.flatnonzero(mask).astype(np.float64)
    out[mask] = spline(x_missing).astype(np.float32)
    return out


def linear_interp(series: FloatArray, missing_mask: BoolArray) -> FloatArray:
    """Fill selected missing values using linear interpolation."""
    y = np.asarray(series, dtype=np.float32)
    mask = np.asarray(missing_mask, dtype=bool)
    valid = np.isfinite(y)
    if valid.sum() < 2:
        return y.copy()

    out = y.copy()
    x_all = np.arange(y.shape[0], dtype=np.float64)
    out[mask] = np.interp(x_all[mask], x_all[valid], y[valid]).astype(np.float32)
    return out


def _impute_series(
    series: FloatArray,
    *,
    max_gap_frames: int,
) -> tuple[FloatArray, BoolArray, bool]:
    y = np.asarray(series, dtype=np.float32)
    out = y.copy()
    filled_mask = np.zeros_like(y, dtype=bool)
    had_over_budget_gap = False

    for start, stop in _nan_runs(y):
        gap_len = stop - start
        if gap_len > max_gap_frames:
            had_over_budget_gap = True
            continue
        if start == 0 or stop == len(y):
            had_over_budget_gap = True
            continue

        run_mask = np.zeros_like(y, dtype=bool)
        run_mask[start:stop] = True
        candidate = cubic_spline_interp(out, run_mask)
        if np.isfinite(candidate[start:stop]).all():
            out[start:stop] = candidate[start:stop]
            filled_mask[start:stop] = True
        else:
            had_over_budget_gap = True

    return out, filled_mask, had_over_budget_gap


def _nan_runs(series: FloatArray) -> list[tuple[int, int]]:
    isnan = np.isnan(series)
    runs: list[tuple[int, int]] = []
    idx = 0
    while idx < len(isnan):
        if not isnan[idx]:
            idx += 1
            continue
        start = idx
        while idx < len(isnan) and isnan[idx]:
            idx += 1
        runs.append((start, idx))
    return runs
