"""Common contracts for dataset splitters.

Validates: Requirements 5.1, 5.5.
Design: Component 5 Splitting Pipeline - Splitter contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import pandas as pd

__all__ = ["PARTITIONS", "SplitResult", "Splitter"]


PARTITIONS = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class SplitResult:
    """A deterministic split plus metadata needed for versioning."""

    assignments: pd.DataFrame
    policy_per_class: dict[str, str]
    input_manifest_hash: str
    seed: int
    splitter: str

    def __post_init__(self) -> None:
        required = {
            "sample_id",
            "partition",
            "class_policy",
            "fold",
            "input_manifest_hash",
            "splitter",
            "seed",
        }
        missing = required.difference(self.assignments.columns)
        if missing:
            raise ValueError(f"Split assignments missing required columns: {sorted(missing)}")
        invalid = set(self.assignments["partition"].dropna().astype(str)).difference(PARTITIONS)
        if invalid:
            raise ValueError(f"Invalid split partitions: {sorted(invalid)}")
        if not self.input_manifest_hash:
            raise ValueError("input_manifest_hash must be non-empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of the split manifest assignments."""
        return self.assignments.copy()

    def summary(self) -> dict[str, Any]:
        """Return partition counts and metadata for logs/CLI output."""
        counts = self.assignments.groupby("partition").size().to_dict()
        return {
            "splitter": self.splitter,
            "seed": int(self.seed),
            "input_manifest_hash": self.input_manifest_hash,
            "partitions": {partition: int(counts.get(partition, 0)) for partition in PARTITIONS},
            "classes": len(self.policy_per_class),
        }


class Splitter(ABC):
    """Abstract base class for deterministic manifest splitters."""

    @abstractmethod
    def split(self, manifest: pd.DataFrame, seed: int) -> SplitResult:
        """Split ``manifest`` using ``seed``."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable splitter name."""
