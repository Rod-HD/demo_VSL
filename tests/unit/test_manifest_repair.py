from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from vsl.common.paths import PROJECT_ROOT
from vsl.ingestion.manifest_repair import (
    LOCAL_QIPEDC_ACTION,
    QIPEDC_SIGNER_ID,
    build_qipedc_video_index,
    canonicalize_local_qipedc_mirrors,
    drop_invalid_video_rows,
    drop_repaired_video_path_duplicates,
    reassign_trainable_labels,
)


@pytest.fixture
def project_tmp_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("manifest_repair", numbered=True)
    target = PROJECT_ROOT / "runs" / "_test" / "manifest_repair" / base.name
    target.mkdir(parents=True, exist_ok=True)
    try:
        yield target
    finally:
        shutil.rmtree(target, ignore_errors=True)


def test_canonicalizes_local_qipedc_mirror_and_preserves_sample_id(
    project_tmp_path: Path,
) -> None:
    local_video = project_tmp_path / "Dataset" / "Video" / "Nam" / "D0001N.mp4"
    qipedc_video = project_tmp_path / "external" / "qipedc" / "Dataset" / "Videos" / "D0001N.mp4"
    local_video.parent.mkdir(parents=True)
    qipedc_video.parent.mkdir(parents=True)
    payload = b"same-video-bytes"
    local_video.write_bytes(payload)
    qipedc_video.write_bytes(payload)

    df = pd.DataFrame(
        [
            {
                "sample_id": "local__D0001N",
                "source_dataset": "local",
                "label_normalized": "xin chao",
                "signer_id": "local_signer_0",
                "video_path": str(local_video),
                "modality": "video",
            }
        ]
    )

    repaired, report = canonicalize_local_qipedc_mirrors(
        df,
        build_qipedc_video_index(project_tmp_path / "external" / "qipedc"),
    )

    row = repaired.iloc[0]
    assert row["sample_id"] == "local__D0001N"
    assert row["source_dataset"] == "qipedc"
    assert row["source_dataset_before_repair"] == "local"
    assert row["video_path"] == str(qipedc_video)
    assert row["video_path_before_repair"] == str(local_video)
    assert row["signer_id"] == QIPEDC_SIGNER_ID
    assert LOCAL_QIPEDC_ACTION in row["repair_actions"]
    assert len(report) == 1


def test_drops_repaired_duplicate_when_original_qipedc_row_exists(
    project_tmp_path: Path,
) -> None:
    qipedc_video = project_tmp_path / "external" / "qipedc" / "Dataset" / "Videos" / "W0001N.mp4"
    qipedc_video.parent.mkdir(parents=True)
    qipedc_video.write_bytes(b"video")
    df = pd.DataFrame(
        [
            {
                "sample_id": "qipedc__Dataset_Videos_W0001N.mp4",
                "source_dataset": "qipedc",
                "label_normalized": "label",
                "video_path": str(qipedc_video),
                "modality": "video",
                "repair_actions": "",
            },
            {
                "sample_id": "local__W0001N",
                "source_dataset": "qipedc",
                "label_normalized": "label",
                "video_path": str(qipedc_video),
                "modality": "video",
                "repair_actions": LOCAL_QIPEDC_ACTION,
            },
        ]
    )

    kept, report = drop_repaired_video_path_duplicates(df)

    assert kept["sample_id"].tolist() == ["qipedc__Dataset_Videos_W0001N.mp4"]
    assert report.iloc[0]["dropped_sample_id"] == "local__W0001N"
    assert report.iloc[0]["kept_sample_id"] == "qipedc__Dataset_Videos_W0001N.mp4"


def test_drops_missing_and_failed_video_rows(project_tmp_path: Path) -> None:
    good_video = project_tmp_path / "good.mp4"
    good_video.write_bytes(b"not-a-real-video-but-present")
    missing_video = project_tmp_path / "missing.mp4"
    df = pd.DataFrame(
        [
            {
                "sample_id": "ok",
                "source_dataset": "qipedc",
                "label_normalized": "a",
                "video_path": str(good_video),
                "modality": "video",
            },
            {
                "sample_id": "missing",
                "source_dataset": "qipedc",
                "label_normalized": "a",
                "video_path": str(missing_video),
                "modality": "video",
            },
            {
                "sample_id": "failed",
                "source_dataset": "vsl400",
                "label_normalized": "a",
                "video_path": str(good_video),
                "modality": "video",
            },
        ]
    )

    kept, report = drop_invalid_video_rows(df, failed_sample_ids={"failed"})

    assert kept["sample_id"].tolist() == ["ok"]
    assert set(report["sample_id"]) == {"missing", "failed"}
    reasons = dict(zip(report["sample_id"], report["reason"], strict=False))
    assert reasons["missing"] == "missing_video_file"
    assert reasons["failed"] == "extraction_failure"


def test_reassign_trainable_labels_prunes_classes_below_threshold() -> None:
    df = pd.DataFrame(
        [
            {"sample_id": "a1", "label_normalized": "a", "source_dataset": "qipedc"},
            {"sample_id": "a2", "label_normalized": "a", "source_dataset": "qipedc"},
            {"sample_id": "b1", "label_normalized": "b", "source_dataset": "qipedc"},
        ]
    )

    kept, report = reassign_trainable_labels(df, min_samples_per_class=2)

    assert kept["sample_id"].tolist() == ["a1", "a2"]
    assert kept["label_class_idx"].tolist() == [0, 0]
    assert report["sample_id"].tolist() == ["b1"]
