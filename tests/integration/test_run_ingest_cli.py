"""Integration test for ``scripts/run_ingest.py`` (task 3.10).

Spawns the CLI as a subprocess against synthetic pre-staged adapter
directories and checks that the script:

* parses ``--config``, ``--skip-download``, and ``--out-root`` correctly,
* writes a resolved config + run log under ``runs/{run_id}/``,
* enumerates each adapter's pre-staged files via ``iter_samples`` and
  prints them in the summary block,
* delegates the merge step to ``vsl.ingestion.pipeline.run_ingestion_pipeline``
  (task 3.9). When that module is not yet implemented the test is marked
  ``xfail(strict=False)`` so it doesn't block CI but flips to passing
  automatically once 3.9 lands.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from vsl.common.paths import PROJECT_ROOT


SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_ingest.py"
EXAMPLE_CONFIG = PROJECT_ROOT / "configs" / "runs" / "example_ingest.yaml"

# Detect whether task 3.9 has landed yet so we only xfail when necessary.
_PIPELINE_AVAILABLE = (
    importlib.util.find_spec("vsl.ingestion.pipeline") is not None
)


# ---------------------------------------------------------------------------
# Synthetic staging fixtures
# ---------------------------------------------------------------------------


def _write_dummy_video(path: Path) -> None:
    """Write a small placeholder file with a video extension.

    The adapters do not parse video bytes; they only look at the file
    extension and directory layout. A 16-byte stub is enough to make the
    file pass ``Path.is_file()`` checks.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 16)


def _seed_multi_vsl(staging_dir: Path) -> int:
    """Seed a Multi-VSL staging directory using the annotations.csv path.

    Returns the expected number of samples (rows that point at present
    files), which the CLI summary should report.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    # Lay out two videos under a {label}/{signer}/file.mp4 tree and
    # reference them from annotations.csv (the preferred input path).
    rows = [
        ("xin chao", "signer_01", "clip_001.mp4"),
        ("cam on", "signer_02", "clip_002.mp4"),
    ]
    for label, signer, fname in rows:
        _write_dummy_video(staging_dir / label / signer / fname)

    csv_path = staging_dir / "annotations.csv"
    lines = ["filename,label,signer_id"]
    for label, signer, fname in rows:
        rel = f"{label}/{signer}/{fname}"
        lines.append(f"{rel},{label},{signer}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


def _seed_vsl400(staging_dir: Path) -> int:
    """Seed a VSL400 staging directory with the extracted/{label}/{signer}/{view}.mp4 layout."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    extracted = staging_dir / "extracted" / "vsl400_chunk0"
    rows = [
        ("hello", "S01", "front.mp4"),
        ("hello", "S01", "side.mp4"),
        ("thank_you", "S02", "front.mp4"),
    ]
    for label, signer, view in rows:
        _write_dummy_video(extracted / label / signer / view)
    return len(rows)


def _seed_voya_vsl(staging_dir: Path) -> int:
    """Seed a VOYA_VSL staging directory with NPZ + sidecar JSON pairs.

    Also writes a ``staged.json`` so the script's ``--skip-download``
    code path can recover ``keypoint_dim`` without re-loading every NPZ.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    keypoints_dir = staging_dir / "keypoints"
    keypoints_dir.mkdir(parents=True, exist_ok=True)

    K, D = 80, 3
    samples = [
        ("voya_001", "xin chao", "voya_signer_a"),
        ("voya_002", "cam on", "voya_signer_b"),
    ]
    chunk_hashes: dict[str, str] = {}
    for sample_id, label, signer in samples:
        T = 8
        kpts = np.random.RandomState(0).rand(T, K, D).astype(np.float32)
        np.savez(keypoints_dir / f"{sample_id}.npz", keypoints=kpts)
        sidecar = {
            "sample_id": sample_id,
            "label": label,
            "signer_id": signer,
            "row_index": 0,
            "keypoint_schema": "voya_vsl_default",
            "keypoint_dim": [K, D],
        }
        (keypoints_dir / f"{sample_id}.meta.json").write_text(
            json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8"
        )
        # The CLI's _restore_voya_keypoint_dim reads either a real
        # xxh3 digest or just the presence of the file via staged.json.
        # We populate a dummy hash entry so the restore path picks up
        # keypoint_dim from staged.json and skips the NPZ scan.
        chunk_hashes[f"{sample_id}.npz"] = "0" * 16

    staged_json = {
        "name": "voya_vsl",
        "source_url": "https://huggingface.co/datasets/Kateht/VOYA_VSL",
        "access_date": "2024-01-01T00:00:00+00:00",
        "repo_id": "Kateht/VOYA_VSL",
        "split": "train",
        "keypoint_schema": "voya_vsl_default",
        "keypoint_dim": [K, D],
        "sample_count": len(samples),
        "chunk_hashes": chunk_hashes,
    }
    (staging_dir / "staged.json").write_text(
        json.dumps(staged_json, indent=2, sort_keys=True), encoding="utf-8"
    )
    return len(samples)


def _seed_qipedc(staging_dir: Path) -> int:
    """Seed a QIPEDC staging directory with {label}/{signer}/{file}.mp4 videos."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        ("xin chao", "qipedc_signer_1", "v01.mp4"),
        ("tam biet", "qipedc_signer_2", "v02.mp4"),
    ]
    for label, signer, fname in rows:
        _write_dummy_video(staging_dir / label / signer / fname)
    return len(rows)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_run_id() -> Iterator[str]:
    """A unique run_id so the test's run directory does not collide.

    Cleans up ``runs/<run_id>/`` afterwards so the integration test is
    repeatable.
    """
    run_id = "example_ingest_pytest"
    yield run_id
    run_dir = PROJECT_ROOT / "runs" / run_id
    if run_dir.is_dir():
        shutil.rmtree(run_dir, ignore_errors=True)


@pytest.fixture
def synthetic_staging() -> dict[str, dict[str, object]]:
    """Build synthetic staging directories under the project root.

    Staging lives under ``runs/<run_id>/_staging`` so it is under
    :data:`PROJECT_ROOT` (Requirement 11.6) and the script's
    ``assert_under_root`` accepts the resolved paths.
    """
    staging_root = (
        PROJECT_ROOT / "runs" / "example_ingest_pytest" / "_staging"
    )
    if staging_root.exists():
        shutil.rmtree(staging_root, ignore_errors=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    multi_vsl_dir = staging_root / "multi_vsl"
    vsl400_dir = staging_root / "vsl400"
    voya_dir = staging_root / "voya_vsl"
    qipedc_dir = staging_root / "qipedc"

    counts = {
        "multi_vsl": _seed_multi_vsl(multi_vsl_dir),
        "vsl400": _seed_vsl400(vsl400_dir),
        "voya_vsl": _seed_voya_vsl(voya_dir),
        "qipedc": _seed_qipedc(qipedc_dir),
    }
    return {
        "root": staging_root,
        "dirs": {
            "multi_vsl": multi_vsl_dir,
            "vsl400": vsl400_dir,
            "voya_vsl": voya_dir,
            "qipedc": qipedc_dir,
        },
        "counts": counts,
    }


@pytest.fixture
def out_root() -> Iterator[Path]:
    """Per-test ``out_root`` under the project root (Requirement 11.6)."""
    out = PROJECT_ROOT / "runs" / "example_ingest_pytest" / "_outputs"
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    yield out
    # Best-effort cleanup; ignore Windows file-locking surprises.
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)


@pytest.fixture
def synthetic_config(
    synthetic_staging: dict[str, dict[str, object]],
    out_root: Path,
    isolated_run_id: str,
) -> Path:
    """Write a YAML config that points each adapter at its synthetic staging dir.

    The config file lives under ``runs/<isolated_run_id>/_config/`` rather
    than in pytest's ``tmp_path`` because :func:`vsl.common.config.load_run`
    asserts the config path lives under :data:`PROJECT_ROOT`
    (Requirement 11.6) and pytest's ``tmp_path`` is on a different drive
    in this workspace.
    """
    staging_dirs = synthetic_staging["dirs"]

    def _rel(p: Path) -> str:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()

    yaml_text = (
        f"run_id: {isolated_run_id}\n"
        "seed: 42\n"
        "logging:\n"
        "  level: INFO\n"
        "ingestion:\n"
        "  adapters:\n"
        "    - name: multi_vsl\n"
        f"      staging_dir: {_rel(staging_dirs['multi_vsl'])}\n"
        "      hf_repo_id: Etdihatthoc/Multi-VSL\n"
        "    - name: vsl400\n"
        f"      staging_dir: {_rel(staging_dirs['vsl400'])}\n"
        "      record_id: \"17943574\"\n"
        "    - name: voya_vsl\n"
        f"      staging_dir: {_rel(staging_dirs['voya_vsl'])}\n"
        "      repo_id: Kateht/VOYA_VSL\n"
        "      split: train\n"
        "    - name: qipedc\n"
        f"      staging_dir: {_rel(staging_dirs['qipedc'])}\n"
        "  alias_table_path: configs/ingestion/alias_table.yaml\n"
        "  unmapped_policy: drop\n"
        "  local_manifest_path: data/manifests/nam_546_local.parquet\n"
        f"  out_root: {_rel(out_root)}\n"
    )
    cfg_dir = PROJECT_ROOT / "runs" / isolated_run_id / "_config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "test_ingest.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    return cfg_path


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.xfail(
    not _PIPELINE_AVAILABLE,
    strict=False,
    reason="task 3.9 pipeline not yet implemented",
)
class TestRunIngestCli:
    """End-to-end CLI test against synthetic pre-staged adapter directories."""

    def test_skip_download_dry_run(
        self,
        synthetic_config: Path,
        synthetic_staging: dict[str, dict[str, object]],
        out_root: Path,
        isolated_run_id: str,
    ) -> None:
        cmd = [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(synthetic_config),
            "--skip-download",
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

        # On task 3.9 ready: exit 0 and merged manifests written.
        assert proc.returncode == 0, (
            f"CLI exited with {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}\n"
        )

        # Resolved config + run log land under runs/{run_id}/.
        run_dir = PROJECT_ROOT / "runs" / isolated_run_id
        assert (run_dir / "config.resolved.yaml").is_file()
        assert (run_dir / "run.log").is_file()

        # Output parquet files exist under the temp out_root.
        manifests_dir = out_root / "manifests"
        external_manifest = manifests_dir / "external_merged.parquet"
        final_manifest = manifests_dir / "final_merged.parquet"
        assert external_manifest.is_file(), (
            f"external_merged.parquet not found at {external_manifest}\n"
            f"stdout:\n{proc.stdout}"
        )
        assert final_manifest.is_file(), (
            f"final_merged.parquet not found at {final_manifest}\n"
            f"stdout:\n{proc.stdout}"
        )

        # Summary stdout contains adapter names + sample counts.
        expected_counts = synthetic_staging["counts"]
        for adapter_name, expected in expected_counts.items():
            assert adapter_name in proc.stdout, (
                f"Adapter {adapter_name!r} missing from stdout:\n{proc.stdout}"
            )
            assert f"{adapter_name}: {expected}" in proc.stdout, (
                f"Expected '{adapter_name}: {expected}' in stdout:\n"
                f"{proc.stdout}"
            )

        # Standard summary keys we always emit.
        for key in ("skip_download", "out_root", "per_adapter_counts"):
            assert key in proc.stdout, (
                f"Summary key {key!r} missing from stdout:\n{proc.stdout}"
            )
