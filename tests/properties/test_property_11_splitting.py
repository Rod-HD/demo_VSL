from __future__ import annotations

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.splitting import SignerHoldoutSplitter


@given(
    n=st.integers(min_value=12, max_value=80),
    seed=st.integers(min_value=0, max_value=2**16),
)
@settings(max_examples=100)
def test_splitting_honors_ratios_prevents_leakage_complete_and_deterministic(
    n: int, seed: int
) -> None:
    manifest = pd.DataFrame(
        {
            "sample_id": [f"s{i:03d}" for i in range(n)],
            "signer_id": [f"u{i:03d}" for i in range(n)],
            "label_class_idx": [i % 5 for i in range(n)],
        }
    )
    splitter = SignerHoldoutSplitter(ratios=(0.70, 0.15, 0.15))

    first = splitter.split(manifest, seed=seed)
    second = splitter.split(manifest, seed=seed)

    assert first.input_manifest_hash == second.input_manifest_hash
    pd.testing.assert_frame_equal(first.assignments, second.assignments)
    assert set(first.assignments["sample_id"]) == set(manifest["sample_id"])
    assert len(first.assignments) == len(manifest)

    joined = first.assignments.merge(manifest[["sample_id", "signer_id"]], on="sample_id")
    assert joined.groupby("signer_id")["partition"].nunique().max() == 1

    counts = first.assignments.groupby("partition").size().to_dict()
    assert abs(counts.get("train", 0) - round(n * 0.70)) <= 2
    assert abs(counts.get("val", 0) - round(n * 0.15)) <= 2
    assert abs(counts.get("test", 0) - round(n * 0.15)) <= 2
