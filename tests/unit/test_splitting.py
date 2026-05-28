from __future__ import annotations

import pandas as pd
import pytest

from vsl.splitting import (
    KFoldSplitter,
    LeaveOneSignerOutSplitter,
    SignerHoldoutSplitter,
    assert_no_signer_leakage,
    resolve_class_policies,
)


def _manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(12)],
            "signer_id": [f"u{i // 2}" for i in range(12)],
            "label_class_idx": [i % 3 for i in range(12)],
        }
    )


def test_signer_holdout_keeps_each_signer_in_one_partition() -> None:
    manifest = _manifest()
    result = SignerHoldoutSplitter().split(manifest, seed=123)
    joined = result.assignments.merge(manifest[["sample_id", "signer_id"]], on="sample_id")

    assert set(result.assignments["sample_id"]) == set(manifest["sample_id"])
    assert set(result.assignments["partition"]).issubset({"train", "val", "test"})
    assert joined.groupby("signer_id")["partition"].nunique().max() == 1


def test_loso_emits_one_fold_per_signer() -> None:
    manifest = _manifest()
    result = LeaveOneSignerOutSplitter().split(manifest, seed=0)

    assert set(result.assignments["fold"]) == set(range(manifest["signer_id"].nunique()))
    assert set(result.assignments["partition"]) == {"train", "test"}


def test_kfold_emits_k_folds() -> None:
    manifest = _manifest()
    result = KFoldSplitter(k=3).split(manifest, seed=0)

    assert set(result.assignments["fold"]) == {0, 1, 2}
    assert result.assignments.groupby("fold")["sample_id"].nunique().eq(len(manifest)).all()


def test_leakage_check_identifies_leaking_signer() -> None:
    manifest = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "signer_id": ["alice", "alice"],
        }
    )
    assignments = pd.DataFrame(
        {
            "sample_id": ["s1", "s2"],
            "partition": ["train", "test"],
        }
    )

    with pytest.raises(ValueError, match="alice"):
        assert_no_signer_leakage(manifest, assignments)


def test_resolve_class_policies_marks_single_signer_classes_as_kfold() -> None:
    manifest = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "signer_id": ["s1", "s2", "s3", "s3"],
            "label_class_idx": [0, 0, 1, 1],
        }
    )

    assert resolve_class_policies(manifest) == {"0": "signer_holdout", "1": "kfold"}
