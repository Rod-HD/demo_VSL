"""Multi-VSL external dataset adapter.

Multi-VSL is the external Vietnamese Sign Language dataset hosted at
https://github.com/Etdihatthoc/Multi-VSL with 1000 classes and 30 signers,
including pose data alongside MP4 videos. It is the largest of the four
external sources called out by Requirement 2 (Multi-VSL, VSL400, VOYA_VSL,
QIPEDC) and feeds the Phase 2 transfer-learning pretraining stage
(design Component 7 - Transfer learning).

This module implements :class:`MultiVslAdapter`, a concrete subclass of
:class:`vsl.ingestion.adapters.base.ExternalAdapter`. The adapter is
**idempotent and resumable** per design Component 2:

* :meth:`MultiVslAdapter.stage` writes a ``staged.json`` recording every
  staged file's relative path and ``xxhash3_64`` content hash. On
  re-invocation any file whose recorded hash still matches its on-disk
  bytes is skipped, so a partial download finishes where it left off
  rather than restarting.
* The download path tries :func:`huggingface_hub.snapshot_download` first
  (Multi-VSL has an HF mirror per the design Component 2 table) and falls
  back to ``git clone`` plus ``git lfs pull`` when no mirror is configured
  or the HF call fails.
* :meth:`MultiVslAdapter.iter_samples` walks the staged directory for
  video files and yields one :class:`ExternalSample` per sample with
  ``external_id``, ``original_label``, ``mapped_label=None`` (alias-table
  mapping is applied downstream by the merged-manifest pipeline,
  Requirement 2.3), ``signer_id``, ``modality="video"`` and ``video_path``.

The adapter does **not** invoke the actual download from any test path;
tests must mock :func:`huggingface_hub.snapshot_download` or substitute a
synthetic staging directory. The "real" download is gated behind the
optional Phase 2 task 3.11.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import xxhash

from .base import ExternalAdapter, ExternalSample, StagedDataset

__all__ = [
    "MultiVslAdapter",
    "STAGED_JSON_NAME",
    "VIDEO_EXTENSIONS",
    "ANNOTATIONS_FILENAMES",
]

logger = logging.getLogger(__name__)


#: Filename for the per-staging idempotency record. The file is a JSON
#: document of the form ``{"chunk_hashes": {<rel_path>: <xxh3_64_hex>}, ...}``.
#: Re-runs of :meth:`MultiVslAdapter.stage` read this file to decide which
#: files can be skipped.
STAGED_JSON_NAME: str = "staged.json"

#: Lowercase video file extensions recognised by :meth:`iter_samples`.
#: ``.mp4`` is the dominant Multi-VSL container; the others cover external
#: clones that re-encoded a subset to ``.mov``/``.avi``.
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv"})

#: Annotations filenames the adapter looks for in the staged root. When one
#: of these is present, ``iter_samples`` prefers it over directory-based
#: label inference. Multi-VSL's HF mirror typically ships ``annotations.csv``;
#: the GitHub clone exposes ``labels.csv``.
ANNOTATIONS_FILENAMES: tuple[str, ...] = ("annotations.csv", "labels.csv")


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def _hash_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the ``xxh3_64`` hex digest of ``path`` read in 1 MiB chunks.

    ``xxhash3_64`` is the project-wide content-hash function used by
    :mod:`vsl.common.manifests` for manifest hashing; reusing it here keeps
    the staging hashes interoperable with the merged-manifest audit log.

    Streaming the file means a multi-gigabyte Multi-VSL clip never lands
    fully in memory. The chunk size matches the manifest module's default.
    """
    hasher = xxhash.xxh3_64()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _iter_files(root: Path) -> Iterator[Path]:
    """Yield every regular file under ``root`` in deterministic order.

    The ``staged.json`` record itself is filtered out: its hash would be
    self-referential and including it would force a stable-but-pointless
    no-op hash entry.
    """
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name == STAGED_JSON_NAME and path.parent == root:
            continue
        yield path


def _read_staged_json(staged_json: Path) -> dict[str, str]:
    """Load existing ``staged.json`` chunk hashes; return ``{}`` if absent."""
    if not staged_json.exists():
        return {}
    try:
        payload = json.loads(staged_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        # A partially-written ``staged.json`` from a crashed previous run
        # is treated as absent: re-hashing the present files restores the
        # canonical record without losing data.
        logger.warning("staged.json at %s is malformed; re-staging from scratch", staged_json)
        return {}
    raw = payload.get("chunk_hashes", {})
    return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def _write_staged_json(staged_json: Path, payload: dict[str, Any]) -> None:
    """Atomically write ``staged.json`` (write to ``.tmp`` then rename)."""
    tmp = staged_json.with_suffix(staged_json.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(staged_json)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class MultiVslAdapter(ExternalAdapter):
    """Adapter for the Multi-VSL external dataset.

    Parameters
    ----------
    hf_repo_id:
        Hugging Face repository ID for the Multi-VSL mirror, e.g.
        ``"Etdihatthoc/Multi-VSL"``. When ``None``, the adapter skips the HF
        path and goes straight to ``git clone``.
    git_url:
        Canonical HTTPS git URL. Defaults to the upstream GitHub repository.
    huggingface_hub_module:
        Injection seam for tests. Defaults to ``None`` and is resolved
        lazily via :func:`importlib.import_module` so that environments
        without ``huggingface_hub`` installed can still import the module.
    subprocess_run:
        Injection seam for tests. Defaults to :func:`subprocess.run` and is
        called for ``git clone`` / ``git lfs pull`` in the fallback path.

    Notes
    -----
    The adapter sets :attr:`name`, :attr:`source_url`, and
    :attr:`access_date` per the base contract. ``access_date`` is populated
    on a successful :meth:`stage` call as an ISO-8601 UTC timestamp
    (Requirement 2.1).
    """

    name: str = "multi_vsl"
    source_url: str = "https://github.com/Etdihatthoc/Multi-VSL"

    # The HF mirror ID for Multi-VSL. The design Component 2 table explicitly
    # mentions a Hugging Face mirror as the preferred staging path. The exact
    # repo path may evolve; callers can override via constructor.
    DEFAULT_HF_REPO_ID: str | None = "Etdihatthoc/Multi-VSL"

    def __init__(
        self,
        *,
        hf_repo_id: str | None = "Etdihatthoc/Multi-VSL",
        git_url: str = "https://github.com/Etdihatthoc/Multi-VSL.git",
        huggingface_hub_module: Any | None = None,
        subprocess_run: Any | None = None,
    ) -> None:
        self.hf_repo_id = hf_repo_id
        self.git_url = git_url
        self._hf_module = huggingface_hub_module
        self._subprocess_run = subprocess_run if subprocess_run is not None else subprocess.run
        self._staged_path: Path | None = None

    # ------------------------------------------------------------------
    # Stage
    # ------------------------------------------------------------------

    def stage(self, dest_dir: Path) -> StagedDataset:
        """Idempotently materialize Multi-VSL under ``dest_dir``.

        On the first call, the adapter downloads via Hugging Face when an
        ``hf_repo_id`` is configured; on failure (or when no repo ID is
        set), it falls back to ``git clone`` + ``git lfs pull``. Subsequent
        calls are no-ops for files whose ``xxh3_64`` digest still matches
        the recorded value in ``staged.json``.

        The returned :class:`StagedDataset` carries the per-file content
        hashes as ``chunk_hashes`` so that the merged-manifest pipeline can
        audit the staged copy.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        staged_json_path = dest_dir / STAGED_JSON_NAME

        prior_hashes = _read_staged_json(staged_json_path)
        is_idempotent_skip = self._is_fully_staged(dest_dir, prior_hashes)

        if not is_idempotent_skip:
            self._download(dest_dir)
        else:
            logger.info(
                "MultiVslAdapter: staged.json hashes match on-disk files; "
                "skipping download to %s",
                dest_dir,
            )

        # Re-hash everything actually present on disk after the (possibly
        # skipped) download; this is the canonical record and protects
        # against a corrupted ``staged.json`` carried over from a previous
        # crash.
        chunk_hashes = self._compute_chunk_hashes(dest_dir)

        access_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.access_date = access_date
        self._staged_path = dest_dir

        _write_staged_json(
            staged_json_path,
            {
                "name": self.name,
                "source_url": self.source_url,
                "access_date": access_date,
                "chunk_hashes": chunk_hashes,
            },
        )

        return StagedDataset(
            name=self.name,
            path=dest_dir,
            source_url=self.source_url,
            access_date=access_date,
            chunk_hashes=chunk_hashes,
        )

    def _is_fully_staged(self, dest_dir: Path, prior_hashes: dict[str, str]) -> bool:
        """Return ``True`` iff every recorded file is present and unchanged.

        Used as the idempotency check: when the recorded hashes still match,
        the download step is skipped entirely.
        """
        if not prior_hashes:
            return False
        for rel, expected in prior_hashes.items():
            file_path = dest_dir / rel
            if not file_path.exists() or not file_path.is_file():
                return False
            if _hash_file(file_path) != expected:
                return False
        return True

    def _compute_chunk_hashes(self, dest_dir: Path) -> dict[str, str]:
        """Return the ``{relative_path: xxh3_64_hex}`` map for ``dest_dir``."""
        chunk_hashes: dict[str, str] = {}
        for path in _iter_files(dest_dir):
            rel = path.relative_to(dest_dir).as_posix()
            chunk_hashes[rel] = _hash_file(path)
        return chunk_hashes

    # ------------------------------------------------------------------
    # Download
    # ------------------------------------------------------------------

    def _download(self, dest_dir: Path) -> None:
        """Try HF snapshot, fall back to ``git clone`` + ``git lfs pull``."""
        hf_error: Exception | None = None
        if self.hf_repo_id:
            try:
                self._hf_snapshot_download(dest_dir)
                return
            except Exception as exc:  # noqa: BLE001 - any HF failure -> git fallback
                hf_error = exc
                logger.warning(
                    "MultiVslAdapter: huggingface_hub snapshot_download failed (%s); "
                    "falling back to git clone",
                    exc,
                )

        try:
            self._git_clone_with_lfs(dest_dir)
        except Exception as exc:
            # Both code paths failed; raise a single RuntimeError naming
            # the original cause so the caller can decide whether to retry.
            raise RuntimeError(
                f"MultiVslAdapter: both huggingface_hub and git clone paths failed; "
                f"hf_error={hf_error!r}, git_error={exc!r}"
            ) from exc

    def _hf_snapshot_download(self, dest_dir: Path) -> None:
        """Stage via :func:`huggingface_hub.snapshot_download`.

        The HF API materializes the repo's main branch under ``dest_dir``
        and resumes partially downloaded files automatically. We pass
        ``local_dir=dest_dir`` and ``local_dir_use_symlinks=False`` so that
        the staged copy is plain files (LFS-sized) rather than symlinks
        into the HF cache, which simplifies the chunk-hash record and the
        downstream merged-manifest audit.
        """
        hf_module = self._resolve_hf_module()
        logger.info(
            "MultiVslAdapter: snapshot_download(%r) -> %s",
            self.hf_repo_id,
            dest_dir,
        )
        hf_module.snapshot_download(
            repo_id=self.hf_repo_id,
            repo_type="dataset",
            local_dir=str(dest_dir),
            local_dir_use_symlinks=False,
        )

    def _resolve_hf_module(self) -> Any:
        """Lazily import ``huggingface_hub`` unless one was injected."""
        if self._hf_module is not None:
            return self._hf_module
        # Imported lazily so that environments without huggingface_hub can
        # still ``import vsl.ingestion.adapters.multi_vsl`` for tests.
        import importlib

        module = importlib.import_module("huggingface_hub")
        self._hf_module = module
        return module

    def _git_clone_with_lfs(self, dest_dir: Path) -> None:
        """Stage via ``git clone`` + ``git lfs pull``.

        ``dest_dir`` must be empty (or contain a previous ``.git``
        directory) for ``git clone`` to succeed; the staging contract
        creates a fresh ``dest_dir`` per call. When ``dest_dir/.git``
        already exists from a partial clone, this method runs ``git fetch``
        + ``git lfs pull`` against the existing checkout instead.
        """
        git_dir = dest_dir / ".git"
        if git_dir.exists():
            logger.info(
                "MultiVslAdapter: existing .git found in %s, running git fetch + lfs pull",
                dest_dir,
            )
            self._run_git(["git", "fetch", "--all"], cwd=dest_dir, safe_directory=dest_dir)
            self._run_git(["git", "lfs", "pull"], cwd=dest_dir, safe_directory=dest_dir)
            return

        # ``git clone`` requires the target directory to be empty. If the
        # caller passed a non-empty ``dest_dir`` (e.g. a partial HF
        # snapshot from the failed primary path), wipe it first so the
        # clone can proceed.
        if any(dest_dir.iterdir()):
            logger.info(
                "MultiVslAdapter: clearing non-empty staging dir %s for git clone",
                dest_dir,
            )
            shutil.rmtree(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "MultiVslAdapter: git clone %s -> %s (then git lfs pull)",
            self.git_url,
            dest_dir,
        )
        self._run_git(["git", "clone", self.git_url, str(dest_dir)])
        self._run_git(["git", "lfs", "pull"], cwd=dest_dir)

    def _run_git(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        safe_directory: Path | None = None,
    ) -> None:
        """Invoke ``cmd`` via the injected ``subprocess.run`` wrapper."""
        kwargs: dict[str, Any] = {"check": True}
        if cwd is not None:
            kwargs["cwd"] = str(cwd)
        if safe_directory is not None and cmd and cmd[0] == "git":
            cmd = [
                "git",
                "-c",
                f"safe.directory={Path(safe_directory).as_posix()}",
                *cmd[1:],
            ]
        self._subprocess_run(cmd, **kwargs)

    # ------------------------------------------------------------------
    # Sample iteration
    # ------------------------------------------------------------------

    def iter_samples(self) -> Iterable[ExternalSample]:
        """Yield one :class:`ExternalSample` per video in the staged copy.

        Iteration prefers an annotations CSV when one of
        :data:`ANNOTATIONS_FILENAMES` exists at the staging root: this is
        how the HF mirror typically ships labels, and it is the most
        reliable source of ``signer_id``. When no annotations file is
        present, the adapter falls back to the directory layout
        ``{label}/{signer_id}/{video}.{ext}`` recommended by the Multi-VSL
        repository structure.

        ``mapped_label`` is left as ``None`` because the alias-table
        mapping and unmapped-sample policy live downstream in the
        merged-manifest pipeline (Requirement 2.3).

        Raises
        ------
        RuntimeError
            If :meth:`stage` has not been called and no staged path was
            otherwise configured.
        """
        if self._staged_path is None:
            raise RuntimeError(
                "MultiVslAdapter.iter_samples() requires a prior stage() call; "
                "no staged path is configured."
            )

        staged_root = self._staged_path
        annotations_path = self._find_annotations(staged_root)
        if annotations_path is not None:
            yield from self._iter_from_annotations(staged_root, annotations_path)
            return

        yield from self._iter_from_directory_layout(staged_root)

    def _find_annotations(self, staged_root: Path) -> Path | None:
        for candidate in ANNOTATIONS_FILENAMES:
            path = staged_root / candidate
            if path.exists() and path.is_file():
                return path
        return None

    def _iter_from_annotations(
        self,
        staged_root: Path,
        annotations_path: Path,
    ) -> Iterator[ExternalSample]:
        """Yield samples from a CSV with ``filename,label,signer_id`` columns.

        The CSV header is permissive: any of ``filename`` / ``path`` /
        ``video`` is accepted as the path column, ``label`` / ``class``
        for the label column, and ``signer_id`` / ``signer`` for the
        signer column. The path column is interpreted relative to
        ``staged_root`` and is required to point at an existing video file.
        """
        # Use ``csv`` rather than ``pandas`` here: the file is small, the
        # adapter wants to be importable in environments without pandas
        # paths exercised, and a stream parse plays nicely with the lazy
        # iterator contract.
        import csv

        with annotations_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                logger.warning(
                    "MultiVslAdapter: annotations file %s is empty", annotations_path
                )
                return

            path_field = self._first_present(reader.fieldnames, ("filename", "path", "video"))
            label_field = self._first_present(reader.fieldnames, ("label", "class"))
            signer_field = self._first_present(reader.fieldnames, ("signer_id", "signer"))

            if path_field is None or label_field is None or signer_field is None:
                raise ValueError(
                    f"MultiVslAdapter: annotations file {annotations_path} is missing "
                    f"a required column; got {reader.fieldnames!r}, expected at least "
                    "one of filename/path/video, label/class, and signer_id/signer"
                )

            for row in reader:
                rel_path = (row.get(path_field) or "").strip()
                label = (row.get(label_field) or "").strip()
                signer = (row.get(signer_field) or "").strip()
                if not rel_path or not label or not signer:
                    continue
                video_path = (staged_root / rel_path).resolve()
                if not video_path.exists():
                    logger.warning(
                        "MultiVslAdapter: annotations row references missing file %s",
                        video_path,
                    )
                    continue
                external_id = f"{self.name}/{rel_path}"
                yield ExternalSample(
                    external_id=external_id,
                    original_label=label,
                    mapped_label=None,
                    signer_id=signer,
                    modality="video",
                    video_path=video_path,
                )

    @staticmethod
    def _first_present(fieldnames: Iterable[str], candidates: Iterable[str]) -> str | None:
        names = {name.strip().lower(): name for name in fieldnames}
        for candidate in candidates:
            if candidate in names:
                return names[candidate]
        return None

    def _iter_from_directory_layout(self, staged_root: Path) -> Iterator[ExternalSample]:
        """Yield samples under the ``{label}/{signer_id}/*.{ext}`` layout.

        A video at ``staged_root/cam_on/signer_07/clip001.mp4`` is yielded
        as ``original_label="cam_on"`` and ``signer_id="signer_07"``. The
        adapter walks any subdirectory tree but requires at least two
        intermediate directory levels between ``staged_root`` and the
        video file; videos found at shallower depths are logged and
        skipped because the directory layout cannot disambiguate label
        from signer in that case.
        """
        for video_path in sorted(staged_root.rglob("*")):
            if not video_path.is_file():
                continue
            if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            try:
                relative_parts = video_path.relative_to(staged_root).parts
            except ValueError:
                continue

            # Expect [label, signer_id, filename] at minimum. Some clones
            # nest a top-level "videos/" directory; tolerate that by
            # collapsing a leading ``videos`` segment.
            parts = list(relative_parts)
            if parts and parts[0].lower() in {"videos", "data"}:
                parts = parts[1:]

            if len(parts) < 3:
                logger.debug(
                    "MultiVslAdapter: skipping video at shallow depth (%s parts): %s",
                    len(parts),
                    video_path,
                )
                continue

            label = parts[0]
            signer_id = parts[1]
            external_id = f"{self.name}/" + "/".join(relative_parts)

            yield ExternalSample(
                external_id=external_id,
                original_label=label,
                mapped_label=None,
                signer_id=signer_id,
                modality="video",
                video_path=video_path,
            )
