from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import torch

from vsl.common.paths import PROJECT_ROOT
from vsl.training.data import (
    KeypointDatasetConfig,
    collate_keypoint_batches,
    load_training_frames,
    make_dataloaders,
    resample_keypoints,
)


def test_resample_keypoints_returns_fixed_frame_count() -> None:
    keypoints = np.arange(4 * 2 * 2, dtype=np.float32).reshape(4, 2, 2)

    resized = resample_keypoints(keypoints, 6)

    assert resized.shape == (6, 2, 2)
    np.testing.assert_allclose(resized[0], keypoints[0])
    np.testing.assert_allclose(resized[-1], keypoints[-1])


def test_load_training_frames_reads_npz_and_resamples_under_project_root() -> None:
    root = PROJECT_ROOT / "runs" / "_pytest_training_data"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    npz_path = root / "sample.npz"
    np.savez(npz_path, keypoints=np.ones((3, 4, 2), dtype=np.float32))

    loaded = load_training_frames(npz_path, target_frames=5)

    assert loaded.shape == (5, 4, 2)
    assert loaded.dtype == np.float32


def test_collate_keypoint_batches_pads_variable_lengths() -> None:
    first = torch.ones((3, 2, 2), dtype=torch.float32)
    second = torch.ones((5, 2, 2), dtype=torch.float32) * 2

    batch = collate_keypoint_batches([(first, 3, 0), (second, 5, 1)])

    assert batch.kpts.shape == (2, 5, 2, 2)
    assert batch.lengths.tolist() == [3, 5]
    assert batch.labels.tolist() == [0, 1]
    assert torch.equal(batch.kpts[0, 3:], torch.zeros((2, 2, 2)))


def test_make_dataloaders_joins_manifest_split_and_loads_batches() -> None:
    root = PROJECT_ROOT / "runs" / "_pytest_training_dataloaders"
    shutil.rmtree(root, ignore_errors=True)
    keypoint_root = root / "keypoints"
    backend_dir = keypoint_root / "mediapipe"
    backend_dir.mkdir(parents=True)

    rows = []
    split_rows = []
    partitions = ["train", "val", "test"]
    for idx, partition in enumerate(partitions):
        sample_id = f"sample_{idx}"
        npz_path = backend_dir / f"{sample_id}.npz"
        np.savez(npz_path, keypoints=np.full((4, 3, 2), idx, dtype=np.float32))
        rows.append(
            {
                "sample_id": sample_id,
                "label_class_idx": idx,
                "keypoint_mediapipe_path": str(npz_path),
            }
        )
        split_rows.append({"sample_id": sample_id, "partition": partition})

    manifest_path = root / "manifest.parquet"
    split_path = root / "split.parquet"
    pd.DataFrame(rows).to_parquet(manifest_path)
    pd.DataFrame(split_rows).to_parquet(split_path)

    loaders = make_dataloaders(
        KeypointDatasetConfig(
            manifest_path=manifest_path,
            split_path=split_path,
            backend="mediapipe",
            batch_size=2,
            target_frames=6,
            keypoint_root=keypoint_root,
            shuffle_train=False,
        )
    )

    train_batch = next(iter(loaders["train"]))

    assert set(loaders) == {"train", "val", "test"}
    assert train_batch.kpts.shape == (1, 6, 3, 2)
    assert train_batch.labels.tolist() == [0]
