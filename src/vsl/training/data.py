"""Dataset and DataLoader helpers for keypoint training runs.

Validates: Requirements 6.2, 6.6.
Design: Component 7 Training - Trainer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from vsl.common.manifests import read_parquet
from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.training.trainer import Batch

__all__ = [
    "KeypointDataset",
    "KeypointDatasetConfig",
    "collate_keypoint_batches",
    "load_training_frames",
    "make_dataloaders",
    "resample_keypoints",
]


_SAFE_SAMPLE_ID = re.compile(r"[^A-Za-z0-9_.-]+")
_PARTITIONS = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class KeypointDatasetConfig:
    manifest_path: Path
    split_path: Path
    backend: str
    batch_size: int = 16
    target_frames: int | None = 30
    num_workers: int = 0
    shuffle_train: bool = True
    keypoint_root: Path = PROJECT_ROOT / "data" / "keypoints"


class KeypointDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Load keypoint NPZ files for one split partition."""

    def __init__(
        self,
        rows: pd.DataFrame,
        *,
        backend: str,
        target_frames: int | None = 30,
        keypoint_root: str | Path = PROJECT_ROOT / "data" / "keypoints",
    ) -> None:
        if target_frames is not None and target_frames < 1:
            raise ValueError("target_frames must be >= 1")
        required = {"sample_id", "label_class_idx"}
        missing = required.difference(rows.columns)
        if missing:
            raise ValueError(f"manifest rows missing required columns: {sorted(missing)}")
        self.rows = rows.reset_index(drop=True).copy()
        self.backend = str(backend)
        self.target_frames = int(target_frames) if target_frames is not None else None
        self.keypoint_root = assert_under_root(Path(keypoint_root))

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows.iloc[int(index)]
        sample_id = str(row["sample_id"])
        keypoints = load_training_frames(
            _keypoint_path(row, backend=self.backend, keypoint_root=self.keypoint_root),
            target_frames=self.target_frames,
        )
        length = int(keypoints.shape[0])
        label = int(row["label_class_idx"])
        return torch.from_numpy(keypoints), length, label


def load_training_frames(path: str | Path, *, target_frames: int | None = 30) -> np.ndarray:
    """Load and optionally resample one keypoint tensor for model input."""
    resolved = assert_under_root(Path(path))
    with np.load(resolved) as data:
        if "keypoints" not in data:
            raise ValueError(f"{resolved} does not contain a 'keypoints' array")
        keypoints = np.asarray(data["keypoints"], dtype=np.float32)
    if keypoints.ndim != 3:
        raise ValueError(f"keypoints must have shape (T, K, D), got {keypoints.shape}")
    if keypoints.shape[0] < 1 or keypoints.shape[1] < 1 or keypoints.shape[2] < 2:
        raise ValueError(f"invalid keypoint shape {keypoints.shape}")
    if target_frames is None:
        return keypoints
    return resample_keypoints(keypoints, int(target_frames))


def resample_keypoints(keypoints: np.ndarray, target_frames: int) -> np.ndarray:
    """Linearly resample a ``(T, K, D)`` tensor to a fixed frame count."""
    if target_frames < 1:
        raise ValueError("target_frames must be >= 1")
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"keypoints must have shape (T, K, D), got {arr.shape}")
    old_t, k_points, coord_dim = arr.shape
    if old_t == target_frames:
        return arr.copy()
    if old_t == 1:
        return np.repeat(arr, target_frames, axis=0)

    old_x = np.linspace(0.0, 1.0, old_t, dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)
    flat = arr.reshape(old_t, k_points * coord_dim)
    out = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
    for column in range(flat.shape[1]):
        values = flat[:, column]
        finite = np.isfinite(values)
        if finite.sum() == 0:
            out[:, column] = np.nan
        elif finite.sum() == 1:
            out[:, column] = values[finite][0]
        else:
            out[:, column] = np.interp(new_x, old_x[finite], values[finite]).astype(np.float32)
    return out.reshape(target_frames, k_points, coord_dim)


def collate_keypoint_batches(items: Sequence[tuple[torch.Tensor, int, int]]) -> Batch:
    """Pad variable-length tensors and return a trainer ``Batch``."""
    if not items:
        raise ValueError("cannot collate an empty batch")
    max_t = max(int(length) for _, length, _ in items)
    k_points = int(items[0][0].shape[1])
    coord_dim = int(items[0][0].shape[2])
    batch = torch.zeros((len(items), max_t, k_points, coord_dim), dtype=torch.float32)
    lengths = torch.empty((len(items),), dtype=torch.long)
    labels = torch.empty((len(items),), dtype=torch.long)
    for idx, (kpts, length, label) in enumerate(items):
        if kpts.shape[1:] != (k_points, coord_dim):
            raise ValueError("all keypoint tensors in a batch must share K and D")
        batch[idx, : int(length)] = kpts[: int(length)]
        lengths[idx] = int(length)
        labels[idx] = int(label)
    return Batch(kpts=batch, lengths=lengths, labels=labels)


def make_dataloaders(config: KeypointDatasetConfig) -> dict[str, DataLoader[Batch]]:
    """Build train/val/test DataLoaders from a manifest and split file."""
    manifest = read_parquet(config.manifest_path)
    split = read_parquet(config.split_path)
    if "partition" not in split.columns:
        raise ValueError("split manifest must contain partition")
    rows = manifest.merge(split[["sample_id", "partition"]], on="sample_id", how="inner")
    missing = len(manifest) - len(rows)
    if missing:
        raise ValueError(f"split manifest is missing {missing} manifest sample_ids")

    loaders: dict[str, DataLoader[Batch]] = {}
    for partition in _PARTITIONS:
        part_rows = rows[rows["partition"].astype(str) == partition].reset_index(drop=True)
        if part_rows.empty:
            raise ValueError(f"split partition {partition!r} has no samples")
        dataset = KeypointDataset(
            part_rows,
            backend=config.backend,
            target_frames=config.target_frames,
            keypoint_root=config.keypoint_root,
        )
        loaders[partition] = DataLoader(
            dataset,
            batch_size=int(config.batch_size),
            shuffle=bool(config.shuffle_train and partition == "train"),
            num_workers=int(config.num_workers),
            collate_fn=collate_keypoint_batches,
            drop_last=False,
        )
    return loaders


def _keypoint_path(row: pd.Series, *, backend: str, keypoint_root: Path) -> Path:
    column = f"keypoint_{backend}_path"
    value: Any = row.get(column)
    if value is not None and not pd.isna(value) and str(value).strip():
        path = Path(str(value))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return assert_under_root(path)

    sample_id = str(row["sample_id"]).strip()
    if not sample_id:
        raise ValueError("sample_id must be non-empty")
    safe_sample_id = _SAFE_SAMPLE_ID.sub("_", sample_id)
    return assert_under_root(Path(keypoint_root) / backend / f"{safe_sample_id}.npz")
