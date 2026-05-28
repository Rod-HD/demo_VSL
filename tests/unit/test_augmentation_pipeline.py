from __future__ import annotations

import pandas as pd

from vsl.augmentation import compute_class_multipliers, effective_sample_count


def test_compute_class_multipliers_reaches_minimum_count() -> None:
    multipliers = compute_class_multipliers({0: 1, 1: 2, 2: 30, 3: 31}, min_samples_per_class=30)

    assert multipliers == {0: 30, 1: 15, 2: 1, 3: 1}
    for label, original_count in {0: 1, 1: 2, 2: 30, 3: 31}.items():
        assert effective_sample_count(original_count, multipliers[label]) >= 30


def test_compute_class_multipliers_accepts_series_counts() -> None:
    counts = pd.Series({10: 3, 20: 10})

    assert compute_class_multipliers(counts, min_samples_per_class=30) == {10: 10, 20: 3}
