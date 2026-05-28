"""Unit tests for ``vsl.ingestion.adapters.multi_vsl``.

Covers tasks.md task 3.3 (Phase 2 - External Dataset Integration):

* :meth:`MultiVslAdapter.stage` happy path via the Hugging Face mirror -
  produces a ``staged.json`` with ``chunk_hashes`` that match the
  on-disk bytes, an ISO-8601 UTC ``access_date``, and a
  :class:`StagedDataset` carrying the expected fields.
* :meth:`MultiVslAdapter.stage` falls back to ``git clone`` + ``git lfs
  pull`` when ``huggingface_hub.snapshot_download`` raises.
* :meth:`MultiVslAdapter.stage` is idempotent: a second call against the
  same staging directory whose files still match the recorded hashes
  performs zero downloads.
* :meth:`MultiVslAdapter.iter_samples` reads an ``annotations.csv``
  with ``filename,label,signer_id`` columns and yields
  :class:`ExternalSample` objects with ``mapped_label is None`` and
  ``modality == "video"``.
* :meth:`MultiVslAdapter.iter_samples` falls back to the
  ``{label}/{signer_id}/*.mp4`` directory layout when no annotations
  file is present, and skips videos at shallow depths.
* :meth:`MultiVslAdapter.iter_samples` raises ``RuntimeError`` when
  invoked before :meth:`stage`.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import xxhash

from vsl.ingestion.adapters.base import ExternalSample, StagedDataset
from vsl.ingestion.adapters.multi_vsl import (
    ANNOTATIONS_FILENAMES,
    STAGED_JSON_NAME,
    VIDEO_EXTENSIONS,
    MultiVslAdapter,
)


# ---------------------------------------------------------------------------
# Helpers - fake huggingface_hub module and fake subprocess.run
# ---------------------------------------------------------------------------


def _xxh3_64_hex(data: bytes) -> str:
    """Return the xxhash3_64 hex digest, matching the adapter's hasher."""
    return xxhash.xxh3_64(data).hexdigest()


# ISO-8601 UTC ``YYYY-MM-DDTHH:MM:SSZ``. The adapter formats access_date
# with ``%Y-%m-%dT%H:%M:%SZ``.
_ISO_8601_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class _FakeHfModule:
    """Fake ``huggingface_hub`` module recording ``snapshot_download`` calls.

    On call, materializes a small set of sentinel files under
    ``local_dir`` so that the adapter's chunk-hash machinery has real
    bytes to digest.
    """

    def __init__(
        self,
        files: dict[str, bytes] | None = None,
        *,
        raise_exc: Exception | None = None,
    ) -> None:
        # Default sentinel layout: one annotation file plus one video.
        self._files: dict[str, bytes] = (
            files
            if files is not None
            else {
                "annotations.csv": (
                    b"filename,label,signer_id\n"
                    b"videos/clip001.mp4,xin_chao,signer_07\n"
                ),
                "videos/clip001.mp4": b"\x00\x00fake-mp4-bytes\xff\xff",
            }
        )
        self._raise_exc = raise_exc
        self.calls: list[dict[str, Any]] = []

    def snapshot_download(
        self,
        *,
        repo_id: str,
        repo_type: str,
        local_dir: str,
        local_dir_use_symlinks: bool,
    ) -> str:
        self.calls.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "local_dir": local_dir,
                "local_dir_use_symlinks": local_dir_use_symlinks,
            }
        )
        if self._raise_exc is not None:
            raise self._raise_exc
        local = Path(local_dir)
        local.mkdir(parents=True, exist_ok=True)
        for rel, data in self._files.items():
            target = local / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return str(local)


class _FakeSubprocess:
    """Fake :func:`subprocess.run` that simulates ``git clone`` + ``git lfs pull``.

    Recorded ``calls`` is a list of ``(cmd_tuple, cwd_or_none)`` pairs,
    inspected by the tests to assert both ``git clone`` and ``git lfs
    pull`` were invoked in order.
    """

    def __init__(self, *, video_bytes: bytes = b"\x00\x01fake-git-clip\xff") -> None:
        self.calls: list[tuple[tuple[str, ...], str | None]] = []
        self._video_bytes = video_bytes

    def __call__(self, cmd: list[str], **kwargs: Any) -> Any:
        cwd = kwargs.get("cwd")
        self.calls.append((tuple(cmd), cwd))

        # ``git clone <url> <dest>`` - create a minimal checkout layout
        # so that the subsequent chunk-hash pass has real files to hash.
        if len(cmd) >= 4 and cmd[0] == "git" and cmd[1] == "clone":
            dest = Path(cmd[3])
            dest.mkdir(parents=True, exist_ok=True)
            git_dir = dest / ".git"
            git_dir.mkdir(parents=True, exist_ok=True)
            (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (dest / "video.mp4").write_bytes(self._video_bytes)
        # ``git lfs pull`` is a no-op for the fake; the bytes were
        # already written by the clone step above.
        return type("CompletedProcess", (), {"returncode": 0})()


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


class TestModuleConstants:
    """The module-level constants are part of the public surface."""

    def test_staged_json_name(self) -> None:
        assert STAGED_JSON_NAME == "staged.json"

    def test_video_extensions_includes_mp4(self) -> None:
        assert ".mp4" in VIDEO_EXTENSIONS
        # All entries are lowercase with leading dot.
        for ext in VIDEO_EXTENSIONS:
            assert ext.startswith(".") and ext.lower() == ext

    def test_annotations_filenames_default_set(self) -> None:
        assert "annotations.csv" in ANNOTATIONS_FILENAMES
        assert "labels.csv" in ANNOTATIONS_FILENAMES


# ---------------------------------------------------------------------------
# stage() - Hugging Face happy path
# ---------------------------------------------------------------------------


class TestStageHuggingFaceHappyPath:
    """``stage`` produces a faithful staged.json on the HF code path."""

    def test_stage_writes_staged_json_and_returns_staged_dataset(
        self, tmp_path: Path
    ) -> None:
        files = {
            "annotations.csv": (
                b"filename,label,signer_id\nvideos/clip001.mp4,xin_chao,signer_07\n"
            ),
            "videos/clip001.mp4": b"\x00\x00fake-mp4-bytes\xff\xff",
        }
        fake_hf = _FakeHfModule(files=files)
        adapter = MultiVslAdapter(huggingface_hub_module=fake_hf)
        dest_dir = tmp_path / "stage"

        result = adapter.stage(dest_dir)

        # The HF download was actually called once with the expected args.
        assert len(fake_hf.calls) == 1
        call = fake_hf.calls[0]
        assert call["repo_id"] == "Etdihatthoc/Multi-VSL"
        assert call["repo_type"] == "dataset"
        assert call["local_dir"] == str(dest_dir)
        assert call["local_dir_use_symlinks"] is False

        # The returned StagedDataset carries the adapter's identity and
        # the correct chunk hashes for every file written by HF.
        assert isinstance(result, StagedDataset)
        assert result.name == "multi_vsl"
        assert result.path == dest_dir
        assert result.source_url == "https://github.com/Etdihatthoc/Multi-VSL"
        assert _ISO_8601_UTC_RE.match(result.access_date), result.access_date
        assert result.chunk_hashes == {
            rel: _xxh3_64_hex(data) for rel, data in files.items()
        }

        # ``staged.json`` is on disk with the same record.
        staged_json_path = dest_dir / STAGED_JSON_NAME
        assert staged_json_path.exists()
        payload = json.loads(staged_json_path.read_text(encoding="utf-8"))
        assert payload["name"] == "multi_vsl"
        assert payload["source_url"] == "https://github.com/Etdihatthoc/Multi-VSL"
        assert payload["access_date"] == result.access_date
        assert payload["chunk_hashes"] == result.chunk_hashes

        # The adapter's own access_date attribute is updated for the
        # downstream merged-manifest writer (Requirement 2.1).
        assert adapter.access_date == result.access_date

    def test_stage_does_not_invoke_subprocess_when_hf_succeeds(
        self, tmp_path: Path
    ) -> None:
        fake_hf = _FakeHfModule()
        fake_subprocess = _FakeSubprocess()
        adapter = MultiVslAdapter(
            huggingface_hub_module=fake_hf,
            subprocess_run=fake_subprocess,
        )

        adapter.stage(tmp_path / "stage")

        assert len(fake_hf.calls) == 1
        assert fake_subprocess.calls == []


# ---------------------------------------------------------------------------
# stage() - git clone + lfs pull fallback
# ---------------------------------------------------------------------------


class TestStageGitFallback:
    """When the HF call fails, fall back to ``git clone`` + ``git lfs pull``."""

    def test_stage_falls_back_to_git_clone_and_lfs_pull(self, tmp_path: Path) -> None:
        fake_hf = _FakeHfModule(raise_exc=RuntimeError("hf mirror unavailable"))
        fake_subprocess = _FakeSubprocess()
        adapter = MultiVslAdapter(
            huggingface_hub_module=fake_hf,
            subprocess_run=fake_subprocess,
        )
        dest_dir = tmp_path / "stage"

        result = adapter.stage(dest_dir)

        # The HF code path was attempted exactly once and rejected.
        assert len(fake_hf.calls) == 1

        # Both ``git clone`` and ``git lfs pull`` were invoked in order.
        commands = [cmd for cmd, _cwd in fake_subprocess.calls]
        assert any(
            cmd[:2] == ("git", "clone") and cmd[-1] == str(dest_dir)
            for cmd in commands
        ), f"expected git clone in {commands}"
        assert ("git", "lfs", "pull") in commands

        clone_idx = next(
            i for i, cmd in enumerate(commands) if cmd[:2] == ("git", "clone")
        )
        lfs_idx = next(
            i for i, cmd in enumerate(commands) if cmd == ("git", "lfs", "pull")
        )
        assert clone_idx < lfs_idx, (
            f"expected git clone before git lfs pull, got {commands}"
        )

        # ``git lfs pull`` runs inside the staged directory.
        for cmd, cwd in fake_subprocess.calls:
            if cmd == ("git", "lfs", "pull"):
                assert cwd == str(dest_dir)

        # Even on the fallback path the StagedDataset is well-formed.
        assert result.path == dest_dir
        assert result.source_url == "https://github.com/Etdihatthoc/Multi-VSL"
        assert _ISO_8601_UTC_RE.match(result.access_date)
        # The fake clone wrote ``.git/HEAD`` and ``video.mp4``; both should
        # appear in the recorded chunk hashes.
        assert ".git/HEAD" in result.chunk_hashes
        assert "video.mp4" in result.chunk_hashes

    def test_existing_checkout_uses_local_safe_directory_config(self, tmp_path: Path) -> None:
        fake_subprocess = _FakeSubprocess()
        adapter = MultiVslAdapter(
            hf_repo_id=None,
            subprocess_run=fake_subprocess,
        )
        dest_dir = tmp_path / "stage"
        (dest_dir / ".git").mkdir(parents=True)

        adapter._git_clone_with_lfs(dest_dir)

        commands = [cmd for cmd, _cwd in fake_subprocess.calls]
        assert commands[0][:3] == ("git", "-c", f"safe.directory={dest_dir.as_posix()}")
        assert commands[0][3:] == ("fetch", "--all")
        assert commands[1][:3] == ("git", "-c", f"safe.directory={dest_dir.as_posix()}")
        assert commands[1][3:] == ("lfs", "pull")


# ---------------------------------------------------------------------------
# stage() - idempotency
# ---------------------------------------------------------------------------


class TestStageIdempotent:
    """A second ``stage`` call on unchanged files performs no download."""

    def test_second_stage_skips_hf_and_subprocess(self, tmp_path: Path) -> None:
        files = {
            "annotations.csv": (
                b"filename,label,signer_id\nvideos/clip001.mp4,xin_chao,signer_07\n"
            ),
            "videos/clip001.mp4": b"\x00\x00fake-mp4-bytes\xff\xff",
        }
        fake_hf = _FakeHfModule(files=files)
        fake_subprocess = _FakeSubprocess()
        adapter = MultiVslAdapter(
            huggingface_hub_module=fake_hf,
            subprocess_run=fake_subprocess,
        )
        dest_dir = tmp_path / "stage"

        first = adapter.stage(dest_dir)
        assert len(fake_hf.calls) == 1
        assert fake_subprocess.calls == []

        # Second call: the recorded hashes still match the on-disk bytes,
        # so the adapter must not invoke either downloader again.
        second = adapter.stage(dest_dir)

        assert len(fake_hf.calls) == 1, (
            "huggingface_hub.snapshot_download should not be called a second time"
        )
        assert fake_subprocess.calls == [], (
            "subprocess.run should not be invoked when the staging dir is already complete"
        )

        # The chunk hashes round-trip identically across calls; access_date
        # is regenerated each call (it captures the most recent stage time).
        assert second.chunk_hashes == first.chunk_hashes
        assert second.path == first.path
        assert second.source_url == first.source_url


# ---------------------------------------------------------------------------
# iter_samples() - annotations CSV
# ---------------------------------------------------------------------------


class TestIterSamplesAnnotations:
    """``iter_samples`` reads ``annotations.csv`` when present."""

    def _build_staged_dir(self, tmp_path: Path) -> Path:
        staged = tmp_path / "stage"
        (staged / "videos").mkdir(parents=True)
        # Two video files referenced by the annotations CSV.
        (staged / "videos" / "clip001.mp4").write_bytes(b"\x00clip001")
        (staged / "videos" / "clip002.mp4").write_bytes(b"\x00clip002")
        # A third row whose video is missing - the adapter must skip it.
        (staged / "annotations.csv").write_text(
            "filename,label,signer_id\n"
            "videos/clip001.mp4,xin_chao,signer_07\n"
            "videos/clip002.mp4,cam_on,signer_03\n"
            "videos/missing.mp4,tam_biet,signer_99\n",
            encoding="utf-8",
        )
        return staged

    def test_iter_samples_yields_external_samples_from_csv(
        self, tmp_path: Path
    ) -> None:
        staged = self._build_staged_dir(tmp_path)
        adapter = MultiVslAdapter()
        # Bypass the actual download: directly point the adapter at the
        # pre-built staging directory. ``iter_samples`` only requires
        # ``_staged_path`` to be set, which is the same private state
        # ``stage`` populates on success.
        adapter._staged_path = staged

        samples = list(adapter.iter_samples())

        # Only the two rows whose videos exist on disk are yielded.
        assert len(samples) == 2
        for sample in samples:
            assert isinstance(sample, ExternalSample)
            assert sample.modality == "video"
            assert sample.mapped_label is None
            assert sample.video_path is not None
            assert sample.video_path.exists()

        labels = {(s.original_label, s.signer_id) for s in samples}
        assert labels == {
            ("xin_chao", "signer_07"),
            ("cam_on", "signer_03"),
        }

        # ``external_id`` carries the adapter name and the relative path.
        external_ids = {s.external_id for s in samples}
        assert external_ids == {
            "multi_vsl/videos/clip001.mp4",
            "multi_vsl/videos/clip002.mp4",
        }


# ---------------------------------------------------------------------------
# iter_samples() - directory layout fallback
# ---------------------------------------------------------------------------


class TestIterSamplesDirectoryLayout:
    """``iter_samples`` infers ``label`` / ``signer_id`` from the directory tree."""

    def test_directory_layout_yields_label_and_signer(self, tmp_path: Path) -> None:
        staged = tmp_path / "stage"
        # Valid layout: {label}/{signer_id}/{video}.mp4
        (staged / "cam_on" / "signer_07").mkdir(parents=True)
        (staged / "cam_on" / "signer_07" / "clip001.mp4").write_bytes(b"a")
        (staged / "xin_chao" / "signer_03").mkdir(parents=True)
        (staged / "xin_chao" / "signer_03" / "clip002.mp4").write_bytes(b"b")
        # Shallow video at depth 1 - no label/signer info, must be skipped.
        (staged / "stray.mp4").write_bytes(b"c")
        # Shallow video at depth 2 - still ambiguous, must be skipped.
        (staged / "cam_on" / "loose.mp4").write_bytes(b"d")
        # Non-video file at the right depth - extension filter must skip it.
        (staged / "cam_on" / "signer_07" / "notes.txt").write_text("ignored")

        adapter = MultiVslAdapter()
        adapter._staged_path = staged

        samples = list(adapter.iter_samples())

        # Exactly the two valid videos are yielded; the shallower ones
        # and the .txt file are filtered out.
        assert len(samples) == 2
        per_label = {(s.original_label, s.signer_id): s for s in samples}
        assert set(per_label.keys()) == {
            ("cam_on", "signer_07"),
            ("xin_chao", "signer_03"),
        }

        for sample in samples:
            assert sample.modality == "video"
            assert sample.mapped_label is None
            assert sample.video_path is not None
            assert sample.video_path.suffix.lower() in VIDEO_EXTENSIONS
            assert sample.external_id.startswith("multi_vsl/")


# ---------------------------------------------------------------------------
# iter_samples() - error when stage() not called
# ---------------------------------------------------------------------------


class TestIterSamplesRequiresStage:
    """Calling ``iter_samples`` before ``stage`` is a hard error."""

    def test_iter_samples_without_stage_raises_runtime_error(self) -> None:
        adapter = MultiVslAdapter()
        with pytest.raises(RuntimeError, match="stage"):
            list(adapter.iter_samples())
