"""Augmentation planning, execution, and sidecar writing.

Validates: Requirements 4.5, 4.6.
Design: Component 4 Augmentation Pipeline - Per-class multiplier and sidecars.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from vsl.augmentation.base import Transform
from vsl.augmentation.transforms import build_transform
from vsl.augmentation.validators import assert_label_invariant
from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.extractors.base import KeypointSequence
from vsl.extractors.storage import load_keypoint_sequence, save_keypoint_sequence

__all__ = [
    "AugmentedArtifact",
    "augment_sequence",
    "build_transforms",
    "compute_class_multipliers",
    "effective_sample_count",
    "run_augmentation_pipeline",
    "write_augmented_sequence",
]


_SAFE_SAMPLE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class AugmentedArtifact:
    """Paths and metadata for one augmented keypoint sequence."""

    sample_id: str
    npz_path: Path
    sidecar_path: Path
    seed: int


def effective_sample_count(n_original: int, multiplier: int) -> int:
    """Return original plus generated sample count for a class."""
    if n_original < 0:
        raise ValueError("n_original must be non-negative")
    if multiplier < 0:
        raise ValueError("multiplier must be non-negative")
    return n_original * max(1, multiplier)


def compute_class_multipliers(
    class_counts: dict[Any, int] | pd.Series,
    *,
    min_samples_per_class: int = 30,
    max_multiplier: int | None = None,
) -> dict[Any, int]:
    """Compute per-class total multipliers needed to reach a minimum count."""
    if min_samples_per_class < 1:
        raise ValueError("min_samples_per_class must be >= 1")
    counts = class_counts.to_dict() if isinstance(class_counts, pd.Series) else dict(class_counts)
    multipliers: dict[Any, int] = {}
    for label, count in counts.items():
        n_original = int(count)
        if n_original < 1:
            raise ValueError(f"class {label!r} has no original samples")
        multiplier = int(math.ceil(min_samples_per_class / n_original))
        multiplier = max(1, multiplier)
        if max_multiplier is not None:
            multiplier = min(multiplier, int(max_multiplier))
        multipliers[label] = multiplier
    return multipliers


def build_transforms(configs: Sequence[dict[str, Any]]) -> list[Transform]:
    """Validate and build enabled transforms from config mappings."""
    assert_label_invariant(list(configs))
    transforms: list[Transform] = []
    for config in configs:
        if not bool(config.get("enabled", True)):
            continue
        transforms.append(build_transform(config))
    if not transforms:
        raise ValueError("At least one augmentation transform must be enabled")
    return transforms


def augment_sequence(
    seq: KeypointSequence,
    transforms: Iterable[Transform],
    *,
    seed: int,
) -> KeypointSequence:
    """Apply transforms in order with a deterministic seed."""
    rng = __import__("numpy").random.default_rng(seed)
    current = seq
    for transform in transforms:
        current = transform(current, rng)
    return current


def write_augmented_sequence(
    sequence: KeypointSequence,
    *,
    original_sample_id: str,
    augmented_index: int,
    backend: str,
    transforms: Sequence[Transform],
    seed: int,
    root: str | Path = PROJECT_ROOT / "data" / "augmented",
) -> AugmentedArtifact:
    """Write one augmented sequence and its provenance sidecar."""
    safe_original = _sanitize_sample_id(original_sample_id)
    sample_id = f"{safe_original}__aug{augmented_index:04d}"
    artifact = save_keypoint_sequence(
        sequence,
        sample_id=sample_id,
        backend=backend,
        root=root,
        extra_metadata={
            "original_sample_id": original_sample_id,
            "augmentation_seed": int(seed),
            "transforms": [
                {"name": transform.name(), "params": transform.params_dict()} for transform in transforms
            ],
        },
    )

    sidecar_path = assert_under_root(Path(root) / backend / f"{sample_id}.json")
    sidecar = {
        "sample_id": sample_id,
        "original_sample_id": original_sample_id,
        "backend": backend,
        "seed": int(seed),
        "transforms": [
            {"name": transform.name(), "params": transform.params_dict()} for transform in transforms
        ],
        "npz_path": str(artifact.npz_path),
    }
    tmp_path = sidecar_path.with_suffix(sidecar_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(sidecar_path)

    return AugmentedArtifact(
        sample_id=sample_id,
        npz_path=artifact.npz_path,
        sidecar_path=sidecar_path,
        seed=int(seed),
    )


def run_augmentation_pipeline(
    manifest: pd.DataFrame,
    *,
    backend: str,
    keypoint_root: str | Path,
    output_root: str | Path,
    transforms: Sequence[Transform],
    min_samples_per_class: int,
    seed: int,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Augment manifest rows that reference NPZ keypoint artifacts."""
    if "label_class_idx" not in manifest.columns:
        raise ValueError("manifest must contain label_class_idx")
    class_counts = manifest.groupby("label_class_idx").size()
    multipliers = compute_class_multipliers(class_counts, min_samples_per_class=min_samples_per_class)
    planned = int(sum(class_counts[label] * (multipliers[label] - 1) for label in class_counts.index))
    summary: dict[str, Any] = {
        "backend": backend,
        "classes": int(len(class_counts)),
        "original_samples": int(len(manifest)),
        "planned_augmented": planned,
        "dry_run": bool(dry_run),
        "written": 0,
    }
    if dry_run:
        return summary

    rng = __import__("numpy").random.default_rng(seed)
    keypoint_dir = assert_under_root(Path(keypoint_root) / backend)
    for _, row in manifest.reset_index(drop=True).iterrows():
        sample_id = str(row["sample_id"])
        label = row["label_class_idx"]
        multiplier = multipliers[label]
        if multiplier <= 1:
            continue
        npz_path = keypoint_dir / f"{_sanitize_sample_id(sample_id)}.npz"
        meta_path = keypoint_dir / f"{_sanitize_sample_id(sample_id)}.meta.json"
        seq = load_keypoint_sequence(npz_path, meta_path)
        for aug_idx in range(1, multiplier):
            aug_seed = int(rng.integers(0, 2**31 - 1))
            augmented = augment_sequence(seq, transforms, seed=aug_seed)
            write_augmented_sequence(
                augmented,
                original_sample_id=sample_id,
                augmented_index=aug_idx,
                backend=backend,
                transforms=transforms,
                seed=aug_seed,
                root=output_root,
            )
            summary["written"] += 1
    return summary


def _sanitize_sample_id(sample_id: str) -> str:
    text = sample_id.strip()
    if not text:
        raise ValueError("sample_id must be non-empty")
    return _SAFE_SAMPLE_ID.sub("_", text)
