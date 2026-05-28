"""Unit tests for ``vsl.ingestion.adapters.qipedc``.

Covers tasks.md task 3.6 (Phase 2 - External Dataset Integration):

* :class:`QipedcAdapter.stage` happy path: Kaggle CLI is invoked, drops
  video files under ``dest_dir``, ``staged.json`` is written with
  ``cli_attempted=True``, ``cli_succeeded=True``, an ISO-8601
  ``access_date`` and the correct per-file ``xxh3_64`` hashes.
* ``stage`` falls back to manually placed files when the Kaggle CLI is
  missing (``FileNotFoundError``) or fails (``subprocess.CalledProcessError``).
* ``stage`` raises :class:`RuntimeError` when neither path produces any
  video, but still writes ``staged.json`` so the run is resumable.
* ``stage`` is idempotent: an already-populated ``dest_dir`` skips the CLI
  entirely; passing ``kaggle_executable=None`` also skips the CLI.
* :meth:`QipedcAdapter.iter_samples` parses the three documented on-disk
  layouts (``label/signer/file``, ``label/file``, root-level ``file``),
  yields samples in deterministic lexicographic order, and refuses to run
  before ``stage`` has been called.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import subprocess
from pathlib import Path
from typing import Callable

import pytest
import xxhash

from vsl.ingestion.adapters.base import ExternalSample, StagedDataset
from vsl.ingestion.adapters.qipedc import (
    DEFAULT_SIGNER_ID,
    VIDEO_EXTENSIONS,
    QipedcAdapter,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_ISO_8601_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)$"
)


def _write_video(path: Path, content: bytes) -> None:
    """Write a synthetic ``.mp4`` payload at ``path`` (parents created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _xxh3_64_hex(content: bytes) -> str:
    """Reference hash that the adapter must match for a given byte string."""
    return xxhash.xxh3_64(content).hexdigest()


def _make_drop_files_runner(
    files: dict[str, bytes],
) -> tuple[Callable[..., subprocess.CompletedProcess[str]], list[list[str]]]:
    """Return a fake ``subprocess.run`` that drops ``files`` under ``-p``.

    The returned runner records each invocation's ``argv`` in the second
    element of the tuple so the caller can assert on the CLI flags. It
    extracts the destination directory from the ``-p <dir>`` flag the
    adapter uses, materializes ``files`` (relative path -> bytes) under
    it, and returns a successful :class:`subprocess.CompletedProcess`.
    """
    invocations: list[list[str]] = []

    def _runner(cmd, check=True, **_kwargs):
        invocations.append(list(cmd))
        # Locate the ``-p`` flag the adapter passes.
        dest = Path(cmd[cmd.index("-p") + 1])
        for relative, payload in files.items():
            _write_video(dest / relative, payload)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    return _runner, invocations


def _make_failing_runner(exc: BaseException) -> Callable[..., object]:
    """Return a fake runner that always raises ``exc`` when invoked."""

    def _runner(cmd, check=True, **_kwargs):  # noqa: ARG001
        raise exc

    return _runner


def _make_exploding_runner() -> Callable[..., object]:
    """Return a runner that fails the test if it is ever called."""

    def _runner(cmd, check=True, **_kwargs):  # noqa: ARG001
        raise AssertionError(
            "subprocess_runner was invoked but the adapter should have "
            "skipped the kaggle CLI on this code path"
        )

    return _runner


def _read_staged_json(dest_dir: Path) -> dict:
    return json.loads((dest_dir / "staged.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# stage() - happy path via Kaggle CLI
# ---------------------------------------------------------------------------


class TestStageHappyPath:
    """The Kaggle CLI succeeds and drops the dataset under ``dest_dir``."""

    def test_cli_success_writes_staged_json_and_returns_dataset(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / "qipedc"
        # Simulate the unzipped layout ``<root>/<label>/<signer>/<file>.mp4``
        # which is the deepest of the three layouts the adapter understands.
        a_bytes = b"fake-mp4-bytes-A"
        b_bytes = b"fake-mp4-bytes-BBBB"
        files = {
            "xin_chao/signer_01/clip_a.mp4": a_bytes,
            "cam_on/signer_02/clip_b.mp4": b_bytes,
        }
        runner, invocations = _make_drop_files_runner(files)

        adapter = QipedcAdapter(
            kaggle_executable="kaggle", subprocess_runner=runner
        )
        result = adapter.stage(dest)

        # CLI was invoked exactly once with the expected positional flags.
        assert len(invocations) == 1
        cmd = invocations[0]
        assert cmd[0] == "kaggle"
        assert cmd[1:3] == ["datasets", "download"]
        assert cmd[cmd.index("-d") + 1] == "aresusayhi/vsl-vietnamese-sign-languages"
        assert cmd[cmd.index("-p") + 1] == str(dest)
        assert "--unzip" in cmd

        # Returned StagedDataset is well-formed.
        assert isinstance(result, StagedDataset)
        assert result.name == "qipedc"
        assert result.path == dest
        assert result.source_url == (
            "https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages"
        )
        assert _ISO_8601_RE.match(result.access_date), result.access_date
        # Adapter caches access_date on itself for the manifest writer.
        assert adapter.access_date == result.access_date
        # Per-file content hashes match the streaming xxh3_64 reference.
        assert result.chunk_hashes == {
            "xin_chao/signer_01/clip_a.mp4": _xxh3_64_hex(a_bytes),
            "cam_on/signer_02/clip_b.mp4": _xxh3_64_hex(b_bytes),
        }

        # ``staged.json`` mirrors the StagedDataset and records CLI status.
        meta = _read_staged_json(dest)
        assert meta["name"] == "qipedc"
        assert meta["source_url"] == result.source_url
        assert meta["kaggle_dataset_slug"] == "aresusayhi/vsl-vietnamese-sign-languages"
        assert meta["cli_attempted"] is True
        assert meta["cli_succeeded"] is True
        assert meta["cli_error"] is None
        assert meta["access_date"] == result.access_date
        assert meta["chunk_hashes"] == result.chunk_hashes

    def test_access_date_is_recent_utc(self, tmp_path: Path) -> None:
        dest = tmp_path / "qipedc"
        runner, _ = _make_drop_files_runner({"a/s/clip.mp4": b"x"})
        adapter = QipedcAdapter(
            kaggle_executable="kaggle", subprocess_runner=runner
        )

        before = _dt.datetime.now(tz=_dt.timezone.utc).replace(microsecond=0)
        result = adapter.stage(dest)
        after = _dt.datetime.now(tz=_dt.timezone.utc).replace(microsecond=0)

        parsed = _dt.datetime.fromisoformat(result.access_date)
        assert parsed.tzinfo is not None
        assert before <= parsed <= after


# ---------------------------------------------------------------------------
# stage() - manual fallback when the CLI is unavailable / fails
# ---------------------------------------------------------------------------


class TestStageManualFallback:
    """When the Kaggle CLI is missing or errors, manual files are accepted.

    The adapter's pre-check skips the CLI entirely when ``dest_dir``
    already contains video files, so the documented "operator placed
    files manually" workflow exercises the *idempotent* path - the
    runner is never even invoked. The fallback-on-CLI-error path is
    covered by ``test_cli_called_process_error_falls_back_to_partial_download``
    below, which simulates a CLI that wrote a file before crashing.
    """

    def test_cli_missing_with_pre_placed_files_skips_cli(
        self, tmp_path: Path
    ) -> None:
        # Operator workflow: drop files manually, then run the pipeline.
        # The adapter's pre-check finds the existing files and never
        # invokes the CLI, so a missing kaggle binary is irrelevant.
        dest = tmp_path / "qipedc"
        dest.mkdir()
        payload = b"manually-placed-bytes"
        _write_video(dest / "xin_chao" / "manual.mp4", payload)

        # The runner would raise FileNotFoundError if invoked; the test
        # asserts that it is *not* invoked.
        adapter = QipedcAdapter(
            kaggle_executable="kaggle",
            subprocess_runner=_make_failing_runner(
                FileNotFoundError("kaggle CLI not on PATH")
            ),
        )
        result = adapter.stage(dest)

        meta = _read_staged_json(dest)
        # CLI was *not* attempted because dest_dir already had a video.
        assert meta["cli_attempted"] is False
        assert meta["cli_succeeded"] is False
        assert meta["cli_error"] is None

        # The manual file is still recorded with its content hash.
        rel = "xin_chao/manual.mp4"
        assert rel in result.chunk_hashes
        assert result.chunk_hashes[rel] == _xxh3_64_hex(payload)

    def test_cli_file_not_found_with_partial_files_records_error(
        self, tmp_path: Path
    ) -> None:
        # Exercise the ``except FileNotFoundError`` branch directly: the
        # runner writes one video file before raising, simulating a
        # half-completed CLI invocation. The adapter must record the
        # exception name in ``cli_error`` and still pick up the file.
        dest = tmp_path / "qipedc"
        payload = b"partial-bytes-fnf"

        def _runner(cmd, check=True, **_kwargs):  # noqa: ARG001
            target = Path(cmd[cmd.index("-p") + 1])
            _write_video(target / "label" / "clip.mp4", payload)
            raise FileNotFoundError("kaggle CLI vanished mid-run")

        adapter = QipedcAdapter(
            kaggle_executable="kaggle", subprocess_runner=_runner
        )
        result = adapter.stage(dest)

        meta = _read_staged_json(dest)
        assert meta["cli_attempted"] is True
        assert meta["cli_succeeded"] is False
        assert meta["cli_error"] is not None
        assert "FileNotFoundError" in meta["cli_error"]

        rel = "label/clip.mp4"
        assert result.chunk_hashes[rel] == _xxh3_64_hex(payload)

    def test_cli_called_process_error_falls_back_to_partial_download(
        self, tmp_path: Path
    ) -> None:
        # Simulate a CLI that crashes part-way through but managed to
        # write one file before exiting non-zero (auth error after a
        # streamed redirect, network drop, etc). The adapter must record
        # the failure with the CLI's returncode and still pick up the
        # files that *did* land.
        dest = tmp_path / "qipedc"
        payload = b"partial-download-bytes"

        def _runner(cmd, check=True, **_kwargs):  # noqa: ARG001
            target = Path(cmd[cmd.index("-p") + 1])
            _write_video(target / "label" / "clip.mp4", payload)
            raise subprocess.CalledProcessError(
                returncode=2, cmd=cmd, output="", stderr="auth failed"
            )

        adapter = QipedcAdapter(
            kaggle_executable="kaggle", subprocess_runner=_runner
        )
        result = adapter.stage(dest)

        meta = _read_staged_json(dest)
        assert meta["cli_attempted"] is True
        assert meta["cli_succeeded"] is False
        # The recorded error mentions the exception type and the
        # non-zero returncode for debugging.
        assert meta["cli_error"] is not None
        assert "CalledProcessError" in meta["cli_error"]
        assert "2" in meta["cli_error"]

        rel = "label/clip.mp4"
        assert rel in result.chunk_hashes
        assert result.chunk_hashes[rel] == _xxh3_64_hex(payload)

    def test_cli_missing_and_dest_dir_empty_raises_runtime_error(
        self, tmp_path: Path
    ) -> None:
        # Neither the CLI nor the operator produced a video file: the
        # adapter must raise but still leave a partial-state staged.json
        # behind so a later run can resume without losing provenance.
        dest = tmp_path / "qipedc"
        dest.mkdir()

        adapter = QipedcAdapter(
            kaggle_executable="kaggle",
            subprocess_runner=_make_failing_runner(
                FileNotFoundError("kaggle CLI not on PATH")
            ),
        )
        with pytest.raises(RuntimeError, match="no video files found"):
            adapter.stage(dest)

        # The sidecar is still there for resume.
        meta = _read_staged_json(dest)
        assert meta["cli_attempted"] is True
        assert meta["cli_succeeded"] is False
        assert meta["chunk_hashes"] == {}
        assert meta["cli_error"] is not None
        assert "FileNotFoundError" in meta["cli_error"]


# ---------------------------------------------------------------------------
# stage() - idempotency / no-CLI-mode
# ---------------------------------------------------------------------------


class TestStageIdempotency:
    """Re-invocation and ``kaggle_executable=None`` skip the CLI step."""

    def test_existing_videos_skip_cli(self, tmp_path: Path) -> None:
        dest = tmp_path / "qipedc"
        dest.mkdir()
        payload = b"already-staged-bytes"
        _write_video(dest / "xin_chao" / "clip.mp4", payload)

        # The runner would fail the test if invoked.
        adapter = QipedcAdapter(
            kaggle_executable="kaggle",
            subprocess_runner=_make_exploding_runner(),
        )
        result = adapter.stage(dest)

        meta = _read_staged_json(dest)
        assert meta["cli_attempted"] is False
        assert meta["cli_succeeded"] is False
        assert meta["cli_error"] is None

        rel = "xin_chao/clip.mp4"
        assert result.chunk_hashes[rel] == _xxh3_64_hex(payload)

    def test_kaggle_executable_none_skips_cli(self, tmp_path: Path) -> None:
        dest = tmp_path / "qipedc"
        dest.mkdir()
        payload = b"manual-only-bytes"
        _write_video(dest / "label" / "clip.mp4", payload)

        adapter = QipedcAdapter(
            kaggle_executable=None,
            subprocess_runner=_make_exploding_runner(),
        )
        result = adapter.stage(dest)

        meta = _read_staged_json(dest)
        assert meta["cli_attempted"] is False
        assert meta["cli_succeeded"] is False
        assert meta["cli_error"] is None
        assert result.chunk_hashes["label/clip.mp4"] == _xxh3_64_hex(payload)


# ---------------------------------------------------------------------------
# iter_samples()
# ---------------------------------------------------------------------------


class TestIterSamples:
    """Layout parsing, deterministic order, and pre-stage guard."""

    def test_iter_samples_before_stage_raises(self) -> None:
        adapter = QipedcAdapter(kaggle_executable=None)
        with pytest.raises(RuntimeError, match="stage\\(\\) must be called"):
            list(adapter.iter_samples())

    def test_iter_samples_parses_three_layouts(self, tmp_path: Path) -> None:
        dest = tmp_path / "qipedc"
        dest.mkdir()
        # Layout A: <root>/<label>/<signer>/<file>.mp4
        _write_video(dest / "xin_chao" / "signer_01" / "deep.mp4", b"a")
        # Layout B: <root>/<label>/<file>.mp4
        _write_video(dest / "cam_on" / "mid.mp4", b"b")
        # Layout C: <root>/<file>.mp4
        _write_video(dest / "shallow.mp4", b"c")

        adapter = QipedcAdapter(
            kaggle_executable=None,
            subprocess_runner=_make_exploding_runner(),
        )
        adapter.stage(dest)
        samples = list(adapter.iter_samples())

        # Index by external_id for a layout-independent lookup.
        by_id = {s.external_id: s for s in samples}
        assert set(by_id) == {
            "cam_on/mid.mp4",
            "shallow.mp4",
            "xin_chao/signer_01/deep.mp4",
        }

        deep = by_id["xin_chao/signer_01/deep.mp4"]
        assert deep.original_label == "xin_chao"
        assert deep.signer_id == "signer_01"
        assert deep.modality == "video"
        assert deep.video_path == dest / "xin_chao" / "signer_01" / "deep.mp4"
        assert deep.mapped_label is None  # mapping happens downstream
        assert deep.keypoint_path is None

        mid = by_id["cam_on/mid.mp4"]
        assert mid.original_label == "cam_on"
        assert mid.signer_id == DEFAULT_SIGNER_ID == "qipedc_unknown"
        assert mid.video_path == dest / "cam_on" / "mid.mp4"

        shallow = by_id["shallow.mp4"]
        assert shallow.original_label == "shallow"  # file stem
        assert shallow.signer_id == DEFAULT_SIGNER_ID
        assert shallow.video_path == dest / "shallow.mp4"

    def test_iter_samples_uses_qipedc_label_csv_for_dataset_videos(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / "qipedc"
        dest.mkdir()
        labels_dir = dest / "Dataset" / "Labels"
        labels_dir.mkdir(parents=True)
        labels_dir.joinpath("label.csv").write_text(
            "ID,VIDEO,LABEL\n1,D0001N.mp4,địa chỉ\n2,D0002.mp4,tỉnh\n",
            encoding="utf-8",
        )
        _write_video(dest / "Dataset" / "Videos" / "D0001N.mp4", b"a")
        _write_video(dest / "Dataset" / "Videos" / "D0002.mp4", b"b")

        adapter = QipedcAdapter(
            kaggle_executable=None,
            subprocess_runner=_make_exploding_runner(),
        )
        adapter.stage(dest)
        labels = [sample.original_label for sample in adapter.iter_samples()]

        assert labels == ["địa chỉ", "tỉnh"]

    def test_iter_samples_is_deterministic_lexicographic(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / "qipedc"
        dest.mkdir()
        # Create files in non-alphabetical order to ensure the adapter
        # actually sorts them rather than yielding filesystem order.
        rels = [
            "zeta/signer_b/clip.mp4",
            "alpha/signer_a/clip.mp4",
            "alpha/signer_a/aaa.mp4",
            "beta/clip.mp4",
            "top.mp4",
        ]
        for rel in rels:
            _write_video(dest / rel, rel.encode("utf-8"))

        adapter = QipedcAdapter(
            kaggle_executable=None,
            subprocess_runner=_make_exploding_runner(),
        )
        adapter.stage(dest)
        external_ids = [s.external_id for s in adapter.iter_samples()]

        # Lexicographic order over POSIX-style relative paths.
        assert external_ids == sorted(external_ids)
        assert external_ids == [
            "alpha/signer_a/aaa.mp4",
            "alpha/signer_a/clip.mp4",
            "beta/clip.mp4",
            "top.mp4",
            "zeta/signer_b/clip.mp4",
        ]

    def test_iter_samples_yields_external_sample_dataclass(
        self, tmp_path: Path
    ) -> None:
        dest = tmp_path / "qipedc"
        dest.mkdir()
        _write_video(dest / "xin_chao" / "signer_01" / "clip.mp4", b"x")

        adapter = QipedcAdapter(
            kaggle_executable=None,
            subprocess_runner=_make_exploding_runner(),
        )
        adapter.stage(dest)
        samples = list(adapter.iter_samples())

        assert len(samples) == 1
        assert isinstance(samples[0], ExternalSample)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


class TestModuleConstants:
    """Sanity checks on the documented public constants."""

    def test_video_extensions_are_lowercase_with_leading_dot(self) -> None:
        for ext in VIDEO_EXTENSIONS:
            assert ext.startswith(".")
            assert ext == ext.lower()
        # The four common containers the QIPEDC layout description names.
        assert {".mp4", ".avi", ".mov", ".mkv", ".webm"}.issubset(VIDEO_EXTENSIONS)

    def test_default_signer_id_is_qipedc_unknown(self) -> None:
        assert DEFAULT_SIGNER_ID == "qipedc_unknown"
