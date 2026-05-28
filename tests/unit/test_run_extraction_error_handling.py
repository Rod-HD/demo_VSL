from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from vsl.common.paths import PROJECT_ROOT


def _load_run_extraction_module():
    script_path = PROJECT_ROOT / "scripts" / "run_extraction.py"
    spec = importlib.util.spec_from_file_location("run_extraction_for_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FailingVideoExtractor:
    def extract(self, video_path: Path):
        raise RuntimeError(f"Could not open video: {video_path}")

    @property
    def schema_name(self) -> str:
        return "mediapipe_holistic_balanced"

    @property
    def schema_dim(self) -> tuple[int, int]:
        return (80, 3)

    @property
    def version(self) -> str:
        return "test"


def test_run_extraction_records_video_failures_and_continues(monkeypatch) -> None:
    module = _load_run_extraction_module()
    monkeypatch.setattr(
        module,
        "MediaPipeHolisticExtractor",
        lambda **_kwargs: _FailingVideoExtractor(),
    )

    root = PROJECT_ROOT / "runs" / "_test_run_extraction_failure_report"
    root.mkdir(parents=True, exist_ok=True)
    bad_video = root / "bad.mp4"
    bad_video.write_bytes(b"not-a-video")
    manifest_path = root / "manifest.parquet"
    pd.DataFrame(
        [{"sample_id": "bad_sample", "video_path": str(bad_video), "modality": "video"}]
    ).to_parquet(manifest_path)

    cfg = OmegaConf.create(
        {
            "extraction": {
                "manifest_path": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
                "output_root": (root / "keypoints").relative_to(PROJECT_ROOT).as_posix(),
                "report_path": (root / "benchmark.csv").relative_to(PROJECT_ROOT).as_posix(),
                "failure_report_path": (root / "failures.csv").relative_to(PROJECT_ROOT).as_posix(),
                "continue_on_video_error": True,
                "backends": [
                    {
                        "name": "mediapipe",
                        "enabled": True,
                        "schema_name": "mediapipe_holistic_balanced",
                        "config_path": "configs/extractors/mediapipe.yaml",
                    }
                ],
            }
        }
    )

    summary = module._run_extraction(
        cfg,
        selected_backends={"mediapipe"},
        limit=None,
        dry_run=False,
    )

    failures = pd.read_csv(root / "failures.csv")
    assert summary["failed"] == 1
    assert summary["written"] == 0
    assert failures.loc[0, "backend"] == "mediapipe"
    assert failures.loc[0, "sample_id"] == "bad_sample"
    assert "Could not open video" in failures.loc[0, "error_message"]
