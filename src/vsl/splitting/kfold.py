"""Sample-level k-fold splitter for low-resource fallback.

Validates: Requirement 5.3.
Design: Component 5 Splitting Pipeline - KFoldSplitter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vsl.common.manifests import compute_manifest_hash
from vsl.splitting.base import SplitResult, Splitter

__all__ = ["KFoldSplitter"]


@dataclass(frozen=True, slots=True)
class KFoldSplitter(Splitter):
    """Emit sample-level train/test folds."""

    k: int = 5

    def __post_init__(self) -> None:
        if self.k < 2:
            raise ValueError("k must be >= 2")

    @property
    def name(self) -> str:
        return "kfold"

    def split(self, manifest: pd.DataFrame, seed: int) -> SplitResult:
        if "sample_id" not in manifest.columns:
            raise ValueError("manifest must contain sample_id")
        work = manifest.reset_index(drop=True).copy()
        if len(work) < self.k:
            raise ValueError("manifest must contain at least k samples")

        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(len(work))
        fold_ids = np.empty(len(work), dtype=np.int32)
        for fold_idx, sample_indices in enumerate(np.array_split(shuffled, self.k)):
            fold_ids[sample_indices] = fold_idx

        input_hash = compute_manifest_hash(work, ["sample_id"])
        frames: list[pd.DataFrame] = []
        for fold_idx in range(self.k):
            partitions = ["test" if int(item) == fold_idx else "train" for item in fold_ids]
            frames.append(
                pd.DataFrame(
                    {
                        "sample_id": work["sample_id"].astype(str),
                        "partition": partitions,
                        "class_policy": "kfold",
                        "fold": fold_idx,
                        "input_manifest_hash": input_hash,
                        "splitter": self.name,
                        "seed": int(seed),
                    }
                )
            )
        assignments = pd.concat(frames, ignore_index=True)
        policy = _policy_per_class(work, "kfold")
        return SplitResult(assignments, policy, input_hash, int(seed), self.name)


def _policy_per_class(manifest: pd.DataFrame, policy: str) -> dict[str, str]:
    if "label_class_idx" not in manifest.columns:
        return {}
    return {str(label): policy for label in sorted(manifest["label_class_idx"].unique())}
