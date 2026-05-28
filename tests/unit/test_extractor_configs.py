from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from vsl.common.paths import PROJECT_ROOT


def _load_config(name: str):
    cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "extractors" / name)
    OmegaConf.resolve(cfg)
    return cfg


def test_mediapipe_schema_counts_match_design() -> None:
    cfg = _load_config("mediapipe.yaml")

    assert cfg.default_schema == "mediapipe_holistic_balanced"
    balanced = cfg.schemas.mediapipe_holistic_balanced
    minimal = cfg.schemas.mediapipe_holistic_minimal
    full = cfg.schemas.mediapipe_holistic_full

    assert list(balanced.schema_dim) == [80, 3]
    assert len(balanced.pose_indices) == 6
    assert len(balanced.left_hand_indices) == 21
    assert len(balanced.right_hand_indices) == 21
    assert len(balanced.face_subset_indices) == 32

    assert list(minimal.schema_dim) == [63, 3]
    assert len(minimal.pose_indices) == 11
    assert len(minimal.face_subset_indices) == 10

    assert list(full.schema_dim) == [543, 3]
    assert full.face_subset_indices == "all"


def test_mmpose_schema_counts_match_design() -> None:
    cfg = _load_config("mmpose.yaml")

    assert cfg.default_schema == "mmpose_wholebody_balanced"
    balanced = cfg.schemas.mmpose_wholebody_balanced
    minimal = cfg.schemas.mmpose_wholebody_minimal
    full = cfg.schemas.mmpose_wholebody_full

    assert list(balanced.schema_dim) == [80, 2]
    assert len(balanced.pose_indices) == 6
    assert len(balanced.left_hand_indices) == 21
    assert len(balanced.right_hand_indices) == 21
    assert len(balanced.face_subset_indices) == 32

    assert list(minimal.schema_dim) == [63, 2]
    assert len(minimal.pose_indices) == 11
    assert len(minimal.face_subset_indices) == 10

    assert list(full.schema_dim) == [133, 2]
    assert full.wholebody_indices == "all"


def test_extractor_config_files_exist_under_project_root() -> None:
    for rel in ("configs/extractors/mediapipe.yaml", "configs/extractors/mmpose.yaml"):
        path = PROJECT_ROOT / Path(rel)
        assert path.is_file()
        assert path.resolve().is_relative_to(PROJECT_ROOT)
