from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from vsl.common.paths import PROJECT_ROOT


SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_extraction.py"


@pytest.fixture
def extraction_cli_fixture():
    root = PROJECT_ROOT / "runs" / "_test_run_extraction_cli"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)

    video_path = PROJECT_ROOT / "Dataset" / "Video" / "Nam" / "D0001N.mp4"
    manifest_path = root / "manifest.parquet"
    pd.DataFrame(
        [
            {"sample_id": "sample_001", "video_path": str(video_path), "modality": "video"},
            {"sample_id": "sample_002", "video_path": "", "modality": "keypoint"},
        ]
    ).to_parquet(manifest_path)

    config_path = root / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "run_id: _test_run_extraction_cli",
                "seed: 42",
                "logging:",
                "  level: INFO",
                "extraction:",
                f"  manifest_path: {manifest_path.resolve().relative_to(PROJECT_ROOT).as_posix()}",
                f"  output_root: {(root / 'keypoints').resolve().relative_to(PROJECT_ROOT).as_posix()}",
                f"  report_path: {(root / 'report.csv').resolve().relative_to(PROJECT_ROOT).as_posix()}",
                "  backends:",
                "    - name: mediapipe",
                "      enabled: true",
                "      schema_name: mediapipe_holistic_balanced",
                "      config_path: configs/extractors/mediapipe.yaml",
                "    - name: mmpose",
                "      enabled: true",
                "      schema_name: mmpose_wholebody_balanced",
                "      config_path: configs/extractors/mmpose.yaml",
            ]
        ),
        encoding="utf-8",
    )
    yield config_path
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.integration
def test_run_extraction_cli_dry_run(extraction_cli_fixture: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(extraction_cli_fixture),
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Extraction pipeline summary" in proc.stdout
    assert "planned_jobs: 2" in proc.stdout
    assert "video_samples: 1" in proc.stdout
