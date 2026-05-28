from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.augmentation import compute_class_multipliers, effective_sample_count


@given(
    counts=st.dictionaries(
        keys=st.integers(min_value=0, max_value=50),
        values=st.integers(min_value=1, max_value=60),
        min_size=1,
        max_size=20,
    ),
    minimum=st.integers(min_value=1, max_value=80),
)
@settings(max_examples=100)
def test_per_class_multiplier_reaches_minimum_effective_count(
    counts: dict[int, int], minimum: int
) -> None:
    multipliers = compute_class_multipliers(counts, min_samples_per_class=minimum)

    for label, original_count in counts.items():
        assert effective_sample_count(original_count, multipliers[label]) >= minimum
