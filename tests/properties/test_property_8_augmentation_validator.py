from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.augmentation import assert_label_invariant


@given(forbidden=st.sampled_from(["horizontal_flip", "mirror", "rotate_arbitrary"]))
@settings(max_examples=20)
def test_anti_flip_validator_rejects_forbidden_transforms(forbidden: str) -> None:
    with pytest.raises(ValueError, match="Forbidden"):
        assert_label_invariant({"transforms": [{"name": forbidden, "enabled": True}]})


def test_anti_flip_validator_allows_disabled_forbidden_transform() -> None:
    assert_label_invariant({"transforms": [{"name": "mirror", "enabled": False}]})
