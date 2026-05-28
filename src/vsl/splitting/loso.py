"""Leave-one-signer-out splitter.

Validates: Requirement 5.3.
Design: Component 5 Splitting Pipeline - LeaveOneSignerOutSplitter.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from vsl.common.manifests import compute_manifest_hash
from vsl.splitting.base import SplitResult, Splitter

__all__ = ["LeaveOneSignerOutSplitter"]


@dataclass(frozen=True, slots=True)
class LeaveOneSignerOutSplitter(Splitter):
    """Emit one fold per signer with that signer assigned to test."""

    @property
    def name(self) -> str:
        return "loso"

    def split(self, manifest: pd.DataFrame, seed: int) -> SplitResult:
        if "sample_id" not in manifest.columns or "signer_id" not in manifest.columns:
            raise ValueError("manifest must contain sample_id and signer_id")
        work = manifest.reset_index(drop=True).copy()
        signers = sorted(str(item) for item in work["signer_id"].dropna().unique())
        if not signers:
            raise ValueError("LOSO requires at least one signer_id")

        input_hash = compute_manifest_hash(work, ["sample_id"])
        frames: list[pd.DataFrame] = []
        for fold_idx, held_signer in enumerate(signers):
            partitions = ["test" if str(signer) == held_signer else "train" for signer in work["signer_id"]]
            frames.append(
                pd.DataFrame(
                    {
                        "sample_id": work["sample_id"].astype(str),
                        "partition": partitions,
                        "class_policy": "loso",
                        "fold": fold_idx,
                        "input_manifest_hash": input_hash,
                        "splitter": self.name,
                        "seed": int(seed),
                    }
                )
            )
        assignments = pd.concat(frames, ignore_index=True)
        policy = _policy_per_class(work, "loso")
        return SplitResult(assignments, policy, input_hash, int(seed), self.name)


def _policy_per_class(manifest: pd.DataFrame, policy: str) -> dict[str, str]:
    if "label_class_idx" not in manifest.columns:
        return {}
    return {str(label): policy for label in sorted(manifest["label_class_idx"].unique())}
