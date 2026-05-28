"""Integration test for ``scripts/run_curation.py`` (task 2.10).

Spawns the CLI as a subprocess against the real ``Dataset/label.xlsx`` and
``Dataset/Video/Nam/`` source, and checks:

* exit code is 0,
* the curated manifest Parquet exists at the configured path,
* the resolved config + run log land under ``runs/{run_id}/``,
* the summary block prints the expected key/value lines.

Validates: Requirements 1.1, 1.5, 11.5.
Design: Component 1 Curation Pipeline.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vsl.common.paths import PROJECT_ROOT


CONFIG_PATH = PROJECT_ROOT / "configs" / "runs" / "curation_default.yaml"
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_curation.py"
DATASET_XLSX = PROJECT_ROOT / "Dataset" / "label.xlsx"
DATASET_VIDEO_ROOT = PROJECT_ROOT / "Dataset" / "Video" / "Nam"


@pytest.mark.integration
@pytest.mark.skipif(
    not DATASET_XLSX.exists() or not DATASET_VIDEO_ROOT.is_dir(),
    reason="Dataset/label.xlsx or Dataset/Video/Nam/ not present",
)
class TestRunCurationCli:
    """End-to-end CLI test against the real dataset."""

    @pytest.fixture
    def isolated_run_id(self) -> str:
        """A unique run_id so the test's run directory does not collide.

        Cleans up ``runs/<run_id>/`` and the test's manifest/report outputs
        afterwards so the integration test is repeatable.
        """
        run_id = "curation_default_pytest"
        yield run_id
        # Best-effort cleanup; ignore Windows file-locking surprises.
        run_dir = PROJECT_ROOT / "runs" / run_id
        if run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)

    def test_cli_exit_code_zero_and_manifest_written(
        self, isolated_run_id: str, tmp_path: Path
    ) -> None:
        # Output paths under the project root but under runs/{run_id}/_outputs
        # so the test does not mutate the canonical data/ files.
        out_root = PROJECT_ROOT / "runs" / isolated_run_id / "_outputs"
        manifest_out = out_root / "manifest.parquet"
        missing_out = out_root / "missing_files_report.csv"
        dedup_out = out_root / "dedup_log.csv"

        cmd = [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(CONFIG_PATH),
            f"run_id={isolated_run_id}",
            f"curation.manifest_output={manifest_out.relative_to(PROJECT_ROOT).as_posix()}",
            f"curation.missing_files_report={missing_out.relative_to(PROJECT_ROOT).as_posix()}",
            f"curation.dedup_log={dedup_out.relative_to(PROJECT_ROOT).as_posix()}",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )

        # Exit code must be zero. On failure, surface stdout/stderr in the
        # assertion message so the CI log shows what went wrong.
        assert proc.returncode == 0, (
            f"CLI exited with {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}\n"
        )

        # Manifest written at the requested path.
        assert manifest_out.is_file(), (
            f"Curated manifest not found at {manifest_out}\n"
            f"stdout:\n{proc.stdout}"
        )

        # Reports written too.
        assert missing_out.is_file()
        assert dedup_out.is_file()

        # Resolved config + run log land under runs/{run_id}/.
        run_dir = PROJECT_ROOT / "runs" / isolated_run_id
        assert (run_dir / "config.resolved.yaml").is_file()
        assert (run_dir / "run.log").is_file()

        # Summary block prints the expected keys.
        for key in (
            "total",
            "retained",
            "missing",
            "dedup_count",
            "vocab_size",
            "manifest_hash",
        ):
            assert key in proc.stdout, (
                f"Summary key {key!r} missing from stdout:\n{proc.stdout}"
            )

    def test_cli_nonzero_exit_on_vocab_size_mismatch(
        self, isolated_run_id: str
    ) -> None:
        # Force a deliberately wrong expected vocab size; the pipeline
        # should exit non-zero with a vocabulary diagnostic.
        out_root = PROJECT_ROOT / "runs" / isolated_run_id / "_outputs_fail"
        cmd = [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(CONFIG_PATH),
            f"run_id={isolated_run_id}",
            "curation.expected_vocab_size=999",
            f"curation.manifest_output={(out_root / 'manifest.parquet').relative_to(PROJECT_ROOT).as_posix()}",
            f"curation.missing_files_report={(out_root / 'missing.csv').relative_to(PROJECT_ROOT).as_posix()}",
            f"curation.dedup_log={(out_root / 'dedup.csv').relative_to(PROJECT_ROOT).as_posix()}",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        assert proc.returncode != 0
        # Diagnostic mentions the size mismatch.
        assert "Vocabulary size mismatch" in (proc.stdout + proc.stderr)
