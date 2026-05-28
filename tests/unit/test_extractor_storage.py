from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vsl.common.paths import PROJECT_ROOT
from vsl.extractors import KeypointSequence
from vsl.extractors.storage import load_keypoint_sequence, save_keypoint_sequence


@pytest.fixture
def project_tmp_path() -> Path:
    root = PROJECT_ROOT / "runs" / "_test_extractor_storage"
    if root.exists():
        import shutil

        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    yield root
    if root.exists():
        import shutil

        shutil.rmtree(root, ignore_errors=True)


def _sequence() -> KeypointSequence:
    return KeypointSequence(
        keypoints=np.arange(4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2),
        confidence=np.ones((4, 3), dtype=np.float32),
        timestamps=np.arange(4, dtype=np.float64) / 30.0,
        fps=30.0,
        source_video="Dataset/Video/Nam/D0001N.mp4",
        extractor_name="mock",
        extractor_version="0.1",
        schema_name="mock_schema",
    )


def test_save_keypoint_sequence_writes_npz_and_sidecar(project_tmp_path: Path) -> None:
    root = project_tmp_path / "keypoints"

    artifact = save_keypoint_sequence(
        _sequence(),
        sample_id="sample/with spaces",
        backend="mock_backend",
        root=root,
        imputation_fraction=0.25,
        extra_metadata={"quality": "ok"},
    )

    assert artifact.npz_path.is_file()
    assert artifact.metadata_path.is_file()
    assert artifact.npz_path.name == "sample_with_spaces.npz"

    with np.load(artifact.npz_path) as data:
        assert data["keypoints"].shape == (4, 3, 2)
        assert data["confidence"].shape == (4, 3)
        assert data["timestamps"].shape == (4,)

    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    assert metadata["sample_id"] == "sample/with spaces"
    assert metadata["backend"] == "mock_backend"
    assert metadata["schema_dim"] == [3, 2]
    assert metadata["imputation_fraction"] == pytest.approx(0.25)
    assert metadata["quality"] == "ok"


def test_load_keypoint_sequence_round_trips(project_tmp_path: Path) -> None:
    original = _sequence()
    artifact = save_keypoint_sequence(
        original,
        sample_id="sample_001",
        backend="mock_backend",
        root=project_tmp_path / "keypoints",
    )

    loaded = load_keypoint_sequence(artifact.npz_path, artifact.metadata_path)

    assert np.array_equal(loaded.keypoints, original.keypoints)
    assert np.array_equal(loaded.confidence, original.confidence)
    assert np.array_equal(loaded.timestamps, original.timestamps)
    assert loaded.schema_name == original.schema_name


def test_save_keypoint_sequence_rejects_empty_sample_id(project_tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sample_id"):
        save_keypoint_sequence(
            _sequence(),
            sample_id=" ",
            backend="mock_backend",
            root=project_tmp_path / "keypoints",
        )


def test_default_storage_root_is_under_project_root() -> None:
    default_root = PROJECT_ROOT / "data" / "keypoints"
    assert default_root.resolve().is_relative_to(PROJECT_ROOT)
