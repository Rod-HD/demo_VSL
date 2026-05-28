"""Signer-holdout split implementation.

Validates: Requirements 5.1, 5.2, 5.4.
Design: Component 5 Splitting Pipeline - SignerHoldoutSplitter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vsl.common.manifests import compute_manifest_hash
from vsl.splitting.base import PARTITIONS, SplitResult, Splitter

__all__ = ["SignerHoldoutSplitter"]


@dataclass(frozen=True, slots=True)
class SignerHoldoutSplitter(Splitter):
    """Partition signers so every signer's samples land in one split."""

    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)

    def __post_init__(self) -> None:
        if len(self.ratios) != 3:
            raise ValueError("ratios must contain train/val/test values")
        if any(not np.isfinite(value) or value < 0 for value in self.ratios):
            raise ValueError("ratios must be finite non-negative values")
        if not np.isclose(sum(self.ratios), 1.0):
            raise ValueError("ratios must sum to 1.0")

    @property
    def name(self) -> str:
        return "signer_holdout"

    def split(self, manifest: pd.DataFrame, seed: int) -> SplitResult:
        _require_columns(manifest, {"sample_id", "signer_id"})
        if manifest["sample_id"].duplicated().any():
            raise ValueError("manifest sample_id values must be unique for signer holdout")

        work = manifest.reset_index(drop=True).copy()
        work["_split_signer_id"] = [
            _stable_signer_id(signer_id, sample_id)
            for signer_id, sample_id in zip(work["signer_id"], work["sample_id"], strict=True)
        ]

        rng = np.random.default_rng(seed)
        signer_sizes = (
            work.groupby("_split_signer_id", sort=True)
            .size()
            .rename("n")
            .reset_index()
            .sort_values("_split_signer_id", kind="mergesort")
        )
        order = rng.permutation(len(signer_sizes))
        target_counts = {
            partition: float(self.ratios[idx]) * len(work) for idx, partition in enumerate(PARTITIONS)
        }
        current_counts = {partition: 0 for partition in PARTITIONS}
        signer_partition: dict[str, str] = {}

        for row_idx in order:
            signer_id = str(signer_sizes.iloc[int(row_idx)]["_split_signer_id"])
            size = int(signer_sizes.iloc[int(row_idx)]["n"])
            partition = max(
                PARTITIONS,
                key=lambda item: (target_counts[item] - current_counts[item], -PARTITIONS.index(item)),
            )
            signer_partition[signer_id] = partition
            current_counts[partition] += size

        assignments = pd.DataFrame(
            {
                "sample_id": work["sample_id"].astype(str),
                "partition": work["_split_signer_id"].map(signer_partition).astype(str),
                "class_policy": "signer_holdout",
                "fold": pd.Series([pd.NA] * len(work), dtype="Int64"),
                "input_manifest_hash": compute_manifest_hash(work.drop(columns=["_split_signer_id"]), ["sample_id"]),
                "splitter": self.name,
                "seed": int(seed),
            }
        )
        input_hash = str(assignments["input_manifest_hash"].iloc[0])
        policy = _policy_per_class(work)
        return SplitResult(
            assignments=assignments,
            policy_per_class=policy,
            input_manifest_hash=input_hash,
            seed=int(seed),
            splitter=self.name,
        )


def _policy_per_class(manifest: pd.DataFrame) -> dict[str, str]:
    if "label_class_idx" not in manifest.columns:
        return {}
    return {str(label): "signer_holdout" for label in sorted(manifest["label_class_idx"].unique())}


def _stable_signer_id(signer_id: object, sample_id: object) -> str:
    if pd.isna(signer_id) or str(signer_id).strip() == "":
        return f"__sample__{sample_id}"
    return str(signer_id)


def _require_columns(df: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"manifest missing required columns: {sorted(missing)}")
