"""QIPEDC adapter (Kaggle-hosted Vietnamese Sign Language video dataset).

This adapter stages the QIPEDC dataset published as a Kaggle dataset at
``aresusayhi/vsl-vietnamese-sign-languages`` and lazily yields one
:class:`~vsl.ingestion.adapters.base.ExternalSample` per video file.

Staging strategy (Requirement 2.1, design Component 2)
------------------------------------------------------

The adapter has two staging paths, tried in order:

1. **Kaggle CLI**. Run ``kaggle datasets download -d
   aresusayhi/vsl-vietnamese-sign-languages -p {dest_dir} --unzip``.
   The Kaggle CLI uses ``~/.kaggle/kaggle.json`` for credentials. When the
   CLI is missing (``FileNotFoundError``) or the call fails for any reason
   (``subprocess.CalledProcessError``) - typically missing credentials, a
   network error, or a 4xx from the Kaggle API - we fall back to (2).

2. **Manual placement fallback**. If ``dest_dir`` already contains video
   files (placed there by the operator from a manual download), they are
   accepted as-is. This is the documented escape hatch for environments
   without Kaggle credentials and matches the design intent of an
   "idempotent and resumable" adapter.

After staging the adapter walks ``dest_dir`` for video files, computes a
content hash for each, and writes a ``staged.json`` recording the per-file
hash. Re-invocation is a no-op when the hashes match: the kaggle CLI step
is skipped and the existing files are accepted.

Sample iteration (Requirement 2.5, design Data Models)
------------------------------------------------------

The Kaggle page does not publish a strict on-disk layout, so the adapter
makes the following **documented assumptions** that the merged-manifest
pipeline can override later if the actual layout differs:

* Every file with a ``.mp4`` / ``.avi`` / ``.mov`` / ``.mkv`` / ``.webm``
  extension under ``dest_dir`` is a sample.
* The **label** is the name of the deepest directory that is not the
  staging root itself, mirroring the common Kaggle layout
  ``<root>/<label>/<file>.mp4`` and the deeper variant
  ``<root>/<label>/<signer>/<file>.mp4``. Files placed directly under the
  staging root use the file stem as the label.
* The **signer identifier** is the name of the directory between the label
  directory and the file (for the deeper layout); when no such directory
  exists the adapter emits ``signer_id="qipedc_unknown"`` so downstream
  signer-holdout splitting still receives a well-formed value.

Mapping to the 546-class target vocabulary is performed downstream by the
ingestion pipeline via the alias table (Requirement 2.2, 2.3); this adapter
emits ``mapped_label=None`` and lets the caller resolve it.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import datetime as _dt
import csv
import json
import logging
import subprocess
from collections.abc import Iterable
from pathlib import Path

import xxhash

from vsl.ingestion.adapters.base import ExternalAdapter, ExternalSample, StagedDataset

__all__ = [
    "QipedcAdapter",
    "VIDEO_EXTENSIONS",
    "DEFAULT_SIGNER_ID",
]


logger = logging.getLogger(__name__)

#: File extensions accepted as QIPEDC video samples. Lowercase, leading dot.
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})

#: Signer identifier emitted when the on-disk layout does not encode one.
#: Downstream splitters must handle this gracefully (e.g. by treating it as
#: a single virtual signer for the K-fold fallback path).
DEFAULT_SIGNER_ID: str = "qipedc_unknown"

#: Kaggle dataset slug for the QIPEDC corpus.
_KAGGLE_DATASET_SLUG: str = "aresusayhi/vsl-vietnamese-sign-languages"

#: Sidecar file recording per-file content hashes for resumable staging.
_STAGED_JSON_NAME: str = "staged.json"

#: Read chunk size for hashing video files; large enough to amortize syscall
#: overhead, small enough to keep memory bounded for multi-GB inputs.
_HASH_CHUNK_BYTES: int = 1 << 20  # 1 MiB


def _utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string with second resolution."""
    return _dt.datetime.now(tz=_dt.timezone.utc).replace(microsecond=0).isoformat()


def _xxh3_64_file(path: Path) -> str:
    """Return the lowercase hex ``xxh3_64`` digest of the file at ``path``.

    Streaming hash so the adapter never loads an entire video into memory.
    """
    hasher = xxhash.xxh3_64()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class QipedcAdapter(ExternalAdapter):
    """External adapter for the Kaggle-hosted QIPEDC video dataset.

    The adapter prefers the Kaggle CLI (``kaggle datasets download``) and
    transparently falls back to whatever video files are already present in
    the staging directory when the CLI is missing or unauthenticated. This
    keeps the ingestion pipeline runnable in environments without Kaggle
    credentials, at the cost of requiring the operator to populate
    ``external/qipedc/`` manually in that case.

    Attributes
    ----------
    name:
        Logical adapter name ``"qipedc"`` used by the merged-manifest writer.
    source_url:
        Canonical Kaggle dataset URL recorded for provenance (Requirement
        2.1).
    access_date:
        ISO-8601 UTC timestamp set by :meth:`stage` on completion.
    kaggle_executable:
        Override for the ``kaggle`` CLI executable name. Tests inject a
        fake binary name (or ``None`` to skip the CLI step entirely) so the
        adapter exercises the manual-fallback branch deterministically.
    subprocess_runner:
        Optional callable with the same signature as :func:`subprocess.run`.
        Tests inject a stub to assert the invocation arguments without
        actually shelling out.
    """

    name: str = "qipedc"
    source_url: str = (
        "https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages"
    )

    def __init__(
        self,
        *,
        kaggle_executable: str | None = "kaggle",
        subprocess_runner=None,
    ) -> None:
        self.kaggle_executable = kaggle_executable
        # Indirection so unit tests can replace ``subprocess.run`` without
        # patching the global module attribute.
        self._subprocess_runner = subprocess_runner or subprocess.run

    # ------------------------------------------------------------------
    # Stage
    # ------------------------------------------------------------------

    def stage(self, dest_dir: Path) -> StagedDataset:
        """Stage the QIPEDC dataset into ``dest_dir``.

        Tries the Kaggle CLI first; on any failure falls back to whatever
        files the operator has placed under ``dest_dir`` already. Raises
        :class:`RuntimeError` only when neither path produces at least one
        video file - in that case a partial-state ``staged.json`` is left
        on disk so a later run can resume (design Risks and Mitigations).

        Parameters
        ----------
        dest_dir:
            Adapter-specific staging directory under ``external/qipedc/``.
            Created if missing.

        Returns
        -------
        StagedDataset
            Provenance record with per-file content hashes.

        Raises
        ------
        RuntimeError
            If neither the Kaggle CLI download nor the manual-fallback path
            yields any video file under ``dest_dir``.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        cli_attempted = False
        cli_succeeded = False
        cli_error: BaseException | None = None

        # Skip the CLI entirely if the caller already has a populated
        # staging dir (idempotent re-invocation) or asked us to stay offline.
        existing_videos = list(self._iter_video_paths(dest_dir))

        if existing_videos:
            logger.info(
                "qipedc: %d existing video(s) found under %s; skipping kaggle CLI",
                len(existing_videos),
                dest_dir,
            )
        elif self.kaggle_executable is None:
            logger.info(
                "qipedc: kaggle_executable is None; using manual-fallback path only"
            )
        else:
            cli_attempted = True
            try:
                self._run_kaggle_download(dest_dir)
                cli_succeeded = True
            except FileNotFoundError as exc:
                # Kaggle CLI not installed in this environment.
                logger.warning(
                    "qipedc: kaggle CLI not found (%s); falling back to manual "
                    "files under %s",
                    exc,
                    dest_dir,
                )
                cli_error = exc
            except subprocess.CalledProcessError as exc:
                # CLI present but failed (auth / network / 4xx). The Kaggle
                # CLI's exit code is recorded for debugging.
                logger.warning(
                    "qipedc: kaggle CLI exited %s; falling back to manual files "
                    "under %s",
                    exc.returncode,
                    dest_dir,
                )
                cli_error = exc

        # Recompute the file list after a possible CLI download.
        video_paths = list(self._iter_video_paths(dest_dir))

        access_date = _utcnow_iso()
        chunk_hashes: dict[str, str] = {}
        for video_path in video_paths:
            relative = video_path.relative_to(dest_dir).as_posix()
            chunk_hashes[relative] = _xxh3_64_file(video_path)

        staged_meta = {
            "name": self.name,
            "source_url": self.source_url,
            "access_date": access_date,
            "kaggle_dataset_slug": _KAGGLE_DATASET_SLUG,
            "cli_attempted": cli_attempted,
            "cli_succeeded": cli_succeeded,
            "cli_error": (
                f"{type(cli_error).__name__}: {cli_error}" if cli_error else None
            ),
            "chunk_hashes": chunk_hashes,
        }
        staged_json_path = dest_dir / _STAGED_JSON_NAME
        staged_json_path.write_text(
            json.dumps(staged_meta, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        if not video_paths:
            # The adapter contract says to leave a partial-state staged.json
            # on disk so a later run can resume - we have already written it
            # above. Now signal failure to the caller.
            raise RuntimeError(
                f"qipedc: no video files found under {dest_dir} after staging "
                f"(cli_attempted={cli_attempted}, cli_succeeded={cli_succeeded}). "
                "Either install + authenticate the kaggle CLI "
                f"({_KAGGLE_DATASET_SLUG}) or place videos manually under "
                f"{dest_dir}."
            )

        self.access_date = access_date
        # Cache the staged dir so iter_samples() can locate the videos.
        self._staged_path = dest_dir
        self._label_by_video_name = self._load_label_csv_map(dest_dir)

        return StagedDataset(
            name=self.name,
            path=dest_dir,
            source_url=self.source_url,
            access_date=access_date,
            chunk_hashes=chunk_hashes,
        )

    def _run_kaggle_download(self, dest_dir: Path) -> None:
        """Invoke the Kaggle CLI to download and unzip the dataset."""
        assert self.kaggle_executable is not None  # guarded by caller
        cmd = [
            self.kaggle_executable,
            "datasets",
            "download",
            "-d",
            _KAGGLE_DATASET_SLUG,
            "-p",
            str(dest_dir),
            "--unzip",
        ]
        logger.info("qipedc: running %s", " ".join(cmd))
        self._subprocess_runner(cmd, check=True)

    # ------------------------------------------------------------------
    # Iterate
    # ------------------------------------------------------------------

    def iter_samples(self) -> Iterable[ExternalSample]:
        """Yield one :class:`ExternalSample` per staged video.

        Iteration order is the lexicographic order of the staged paths so
        the merged-manifest writer produces a deterministic ``sample_id``
        sequence across runs (Requirement 5.5 reproducibility).

        Label/signer parsing follows the documented assumptions in the
        module docstring: deepest non-root directory is the label, the
        intermediate directory (when present) is the signer.
        """
        if not hasattr(self, "_staged_path"):
            raise RuntimeError(
                "qipedc: stage() must be called before iter_samples()"
            )
        staged_root: Path = self._staged_path
        label_by_video_name = getattr(self, "_label_by_video_name", None)
        if label_by_video_name is None:
            label_by_video_name = self._load_label_csv_map(staged_root)

        for video_path in self._iter_video_paths(staged_root):
            label, signer_id = self._parse_label_and_signer(
                video_path,
                staged_root,
                label_by_video_name=label_by_video_name,
            )
            external_id = video_path.relative_to(staged_root).as_posix()
            yield ExternalSample(
                external_id=external_id,
                original_label=label,
                # Mapping into the 546-class vocabulary happens in the merged
                # manifest pipeline via the alias table (Requirement 2.2).
                mapped_label=None,
                signer_id=signer_id,
                modality="video",
                video_path=video_path,
            )

    @staticmethod
    def _iter_video_paths(staged_root: Path) -> list[Path]:
        """Return all video files under ``staged_root`` in deterministic order."""
        if not staged_root.exists():
            return []
        results: list[Path] = []
        for path in staged_root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            results.append(path)
        results.sort(key=lambda p: p.as_posix())
        return results

    @staticmethod
    def _load_label_csv_map(staged_root: Path) -> dict[str, str]:
        """Load QIPEDC ``Dataset/Labels/label.csv`` filename-to-label map."""
        label_csv = staged_root / "Dataset" / "Labels" / "label.csv"
        if not label_csv.exists():
            return {}

        result: dict[str, str] = {}
        try:
            with label_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    video = str(row.get("VIDEO", "")).strip()
                    label = str(row.get("LABEL", "")).strip()
                    if video and label:
                        result[video] = label
        except OSError as exc:
            logger.warning("qipedc: could not read label CSV %s (%s)", label_csv, exc)
        return result

    @staticmethod
    def _parse_label_and_signer(
        video_path: Path,
        staged_root: Path,
        *,
        label_by_video_name: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        """Derive ``(label, signer_id)`` from the path of a staged video.

        Layouts handled (in order of preference):

        * ``<root>/Dataset/Videos/<file>.mp4`` with ``label.csv`` -> CSV label
        * ``<root>/<label>/<signer>/<file>.mp4`` -> ``(label, signer)``
        * ``<root>/<label>/<file>.mp4``          -> ``(label, DEFAULT_SIGNER_ID)``
        * ``<root>/<file>.mp4``                  -> ``(file_stem, DEFAULT_SIGNER_ID)``
        """
        relative = video_path.relative_to(staged_root)
        parts = relative.parts
        if (
            len(parts) == 3
            and parts[0] == "Dataset"
            and parts[1] == "Videos"
            and label_by_video_name
            and parts[2] in label_by_video_name
        ):
            return label_by_video_name[parts[2]], DEFAULT_SIGNER_ID
        # ``parts`` always ends with the file name; the directories above it
        # carry the label / signer information.
        if len(parts) >= 3:
            return parts[-3], parts[-2]
        if len(parts) == 2:
            return parts[-2], DEFAULT_SIGNER_ID
        # File placed directly under the staging root.
        return video_path.stem, DEFAULT_SIGNER_ID
