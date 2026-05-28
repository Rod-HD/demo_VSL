from __future__ import annotations

import importlib.util
import shutil

import pandas as pd

from vsl.common.paths import PROJECT_ROOT


def _load_module():
    script_path = PROJECT_ROOT / "scripts" / "build_extracted_manifest.py"
    spec = importlib.util.spec_from_file_location("build_extracted_manifest_for_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _touch_artifacts(root, backend: str, sample_id: str) -> None:
    backend_dir = root / backend
    backend_dir.mkdir(parents=True, exist_ok=True)
    (backend_dir / f"{sample_id}.npz").write_bytes(b"npz")
    (backend_dir / f"{sample_id}.meta.json").write_text("{}", encoding="utf-8")


def test_build_extracted_manifest_filters_failures_and_missing_artifacts() -> None:
    module = _load_module()
    root = PROJECT_ROOT / "runs" / "_test_build_extracted_manifest"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)

    try:
        manifest_path = root / "manifest.parquet"
        output_path = root / "final_trainable_extracted.parquet"
        drop_report_path = root / "drop_report.csv"
        failures_path = root / "failures.csv"
        keypoint_root = root / "keypoints"

        pd.DataFrame(
            [
                {
                    "sample_id": "ok_sample",
                    "label_normalized": "xin chao",
                    "source_dataset": "local",
                    "modality": "video",
                    "video_path": str(root / "ok.mp4"),
                },
                {
                    "sample_id": "failed_sample",
                    "label_normalized": "cam on",
                    "source_dataset": "vsl400",
                    "modality": "video",
                    "video_path": str(root / "failed.mp4"),
                },
                {
                    "sample_id": "missing_sample",
                    "label_normalized": "tam biet",
                    "source_dataset": "qipedc",
                    "modality": "video",
                    "video_path": str(root / "missing.mp4"),
                },
            ]
        ).to_parquet(manifest_path)
        pd.DataFrame(
            [
                {
                    "backend": "mmpose",
                    "sample_id": "failed_sample",
                    "video_path": str(root / "failed.mp4"),
                    "error_type": "RuntimeError",
                    "error_message": "Could not open video",
                }
            ]
        ).to_csv(failures_path, index=False)

        _touch_artifacts(keypoint_root, "mediapipe", "ok_sample")
        _touch_artifacts(keypoint_root, "mmpose", "ok_sample")
        _touch_artifacts(keypoint_root, "mediapipe", "failed_sample")
        _touch_artifacts(keypoint_root, "mmpose", "failed_sample")
        _touch_artifacts(keypoint_root, "mediapipe", "missing_sample")

        summary = module.build_extracted_manifest(
            input_manifest_path=manifest_path,
            output_manifest_path=output_path,
            output_root=keypoint_root,
            backends=("mediapipe", "mmpose"),
            failure_report_path=failures_path,
            drop_report_path=drop_report_path,
        )

        output = pd.read_parquet(output_path)
        dropped = pd.read_csv(drop_report_path)

        assert summary["input_rows"] == 3
        assert summary["kept_rows"] == 1
        assert summary["dropped_rows"] == 2
        assert output["sample_id"].tolist() == ["ok_sample"]
        assert output.loc[0, "required_keypoint_backends"] == "mediapipe,mmpose"
        assert "keypoint_mediapipe_path" in output.columns
        assert "keypoint_mmpose_meta_path" in output.columns
        assert set(dropped["sample_id"]) == {"failed_sample", "missing_sample"}
        assert "extraction_failure" in dropped.loc[
            dropped["sample_id"] == "failed_sample", "reason"
        ].iloc[0]
        assert "missing_npz:mmpose" in dropped.loc[
            dropped["sample_id"] == "missing_sample", "reason"
        ].iloc[0]
    finally:
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)
