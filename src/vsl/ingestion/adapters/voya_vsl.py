"""VOYA_VSL external dataset adapter.

VOYA_VSL is a **keypoint-sequence** Vietnamese Sign Language corpus hosted
on Hugging Face at ``Kateht/VOYA_VSL``. Unlike the other external sources
(Multi-VSL, VSL400, QIPEDC) it does **not** ship raw video files; each row
of the dataset is a precomputed ``(T, K, D)`` keypoint tensor with optional
per-frame confidence and timestamps. Per Requirement 2.6 the merged-manifest
pipeline records ``modality="keypoint"``, ``keypoint_schema``, and
``keypoint_dim`` for these samples, and they skip the video → keypoint
extraction stage downstream.

Staging strategy (Requirement 2.1, design Component 2)
------------------------------------------------------

* :func:`datasets.load_dataset` (Hugging Face) handles the upstream
  download and resumable cache management. The adapter passes
  ``cache_dir=dest_dir / "hf_cache"`` so the staging directory is fully
  self-contained on the project's D: drive (Requirement 11.6).
* Each row is materialized to ``dest_dir/keypoints/{sample_id}.npz`` with
  arrays ``keypoints`` (T, K, D), ``confidence`` (T, K) when available, and
  ``timestamps`` (T,) when available. A sidecar ``{sample_id}.meta.json``
  carries the row's ``label`` and ``signer_id``. This per-sample on-disk
  layout matches the Component 3 NPZ-per-sample contract used by
  ``data/keypoints/{backend}/`` so the merged-manifest pipeline can treat
  every keypoint sample uniformly.
* The first row's ``(K, D)`` shape pins the dataset's ``keypoint_dim``;
  rows whose keypoint tensors do not match are logged and skipped
  (Requirement 2.6 - the merged manifest must record a single schema +
  dim per source).
* ``staged.json`` records the source URL, access date, repo ID, split,
  schema, dim, sample count, and a per-NPZ ``xxh3_64`` chunk hash. Re-runs
  whose recorded hashes still match the on-disk bytes skip the
  materialization loop (idempotent + resumable).

Sample iteration (Requirement 2.5)
----------------------------------

:meth:`iter_samples` walks ``dest_dir/keypoints/`` in lexicographic order
and emits one :class:`ExternalSample` per NPZ + sidecar pair, with
``modality="keypoint"``, ``video_path=None``, and the per-source
``keypoint_schema`` / ``keypoint_dim`` values. ``mapped_label`` is left as
``None`` so the alias-table mapping happens downstream in the
merged-manifest pipeline (Requirement 2.3).

Validates: Requirements 2.1, 2.5, 2.6.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import datetime as _dt
import importlib
import json
import logging
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import xxhash

from vsl.curation.normalize import normalize_label as _normalize_for_target
from vsl.ingestion.adapters.base import (
    ExternalAdapter,
    ExternalSample,
    StagedDataset,
)

__all__ = [
    "VoyaVslAdapter",
    "STAGED_JSON_NAME",
    "KEYPOINTS_SUBDIR",
    "DEFAULT_SIGNER_ID",
]


logger = logging.getLogger(__name__)


#: Filename for the per-staging idempotency record. Re-invocation of
#: :meth:`VoyaVslAdapter.stage` reads this file to decide whether the NPZ
#: materialization loop can be skipped.
STAGED_JSON_NAME: str = "staged.json"

#: Subdirectory under ``dest_dir`` that holds ``{sample_id}.npz`` and
#: ``{sample_id}.meta.json`` pairs.
KEYPOINTS_SUBDIR: str = "keypoints"

#: Signer identifier emitted when the source row does not carry one. The
#: downstream signer-holdout splitter must handle this gracefully (it
#: treats the value as a single virtual signer for the K-fold fallback
#: path).
DEFAULT_SIGNER_ID: str = "voya_unknown"

#: Read chunk size for hashing materialized NPZ files. Streamed so a
#: large keypoint sequence never lands fully in memory twice.
_HASH_CHUNK_BYTES: int = 1 << 20  # 1 MiB

#: Conservative pattern for safe sample-id components used in NPZ
#: filenames. Anything outside this set is replaced with ``_`` so the
#: staged paths remain portable across Windows / Linux filesystems.
_SAMPLE_ID_SAFE_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9._-]")

# Hugging Face/datasets progress bars write through tqdm's stderr status
# printer. In non-interactive PowerShell runs that stream can be
# invalid, causing OSError(22) before the dataset is loaded. Keep VOYA
# staging log-only and deterministic.
_PROGRESS_DISABLE_ENV: dict[str, str] = {
    "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TQDM_DISABLE": "1",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string with second resolution."""
    return _dt.datetime.now(tz=_dt.timezone.utc).replace(microsecond=0).isoformat()


def _xxh3_64_file(path: Path) -> str:
    """Return the lowercase hex ``xxh3_64`` digest of the file at ``path``.

    Streamed so the adapter never loads an entire keypoint NPZ into memory.
    """
    hasher = xxhash.xxh3_64()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _safe_sample_id(raw: object, fallback_index: int) -> str:
    """Coerce a row's ID-like field into a filesystem-safe string.

    Hugging Face dataset rows do not always carry an ``id`` column; the
    fallback walks ``signer_id`` + ``label`` + the row index. Whatever the
    source, the result is sanitized so it can serve as an NPZ filename
    component on Windows.
    """
    text = str(raw) if raw is not None else ""
    text = text.strip()
    if not text:
        text = f"sample_{fallback_index:06d}"
    return _SAMPLE_ID_SAFE_RE.sub("_", text)


def _coerce_keypoints(value: Any) -> np.ndarray:
    """Convert a row's ``keypoints`` field to a contiguous ``(T, K, D)`` array.

    Hugging Face datasets typically materialize nested lists as plain
    Python lists (or, when ``with_format("numpy")`` is used, as numpy
    arrays). ``np.asarray`` accepts both. The adapter casts to ``float32``
    to keep the on-disk size predictable.
    """
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(
            f"VOYA_VSL row 'keypoints' must be a 3-D (T, K, D) array; got "
            f"shape={arr.shape!r}, ndim={arr.ndim}"
        )
    return np.ascontiguousarray(arr)


def _coerce_optional_array(value: Any, *, dtype: np.dtype, expected_ndim: int) -> np.ndarray | None:
    """Convert an optional row field (``confidence`` / ``timestamps``) to ndarray.

    Returns ``None`` when the field is absent or ``None``; raises on shape
    mismatch so the caller can log + skip the row.
    """
    if value is None:
        return None
    arr = np.asarray(value, dtype=dtype)
    if arr.ndim != expected_ndim:
        raise ValueError(
            f"expected ndim={expected_ndim}, got shape={arr.shape!r}"
        )
    return np.ascontiguousarray(arr)


def _disable_hf_progress_bars(datasets_module: Any) -> None:
    """Disable Hugging Face progress bars before ``load_dataset``.

    ``datasets`` reads ``HF_DATASETS_DISABLE_PROGRESS_BARS`` during import,
    so this adapter also calls the runtime API when available. The env vars
    are intentionally left set for the process; ingestion CLIs are
    non-interactive jobs and later adapters benefit from the same protection.
    """
    for key, value in _PROGRESS_DISABLE_ENV.items():
        os.environ[key] = value

    disable_datasets = getattr(datasets_module, "disable_progress_bars", None)
    if callable(disable_datasets):
        disable_datasets()
    else:
        utils_module = getattr(datasets_module, "utils", None)
        disable_datasets = getattr(utils_module, "disable_progress_bars", None)
        if callable(disable_datasets):
            disable_datasets()

    try:
        hub_utils = importlib.import_module("huggingface_hub.utils")
    except ModuleNotFoundError:
        return
    disable_hub = getattr(hub_utils, "disable_progress_bars", None)
    if callable(disable_hub):
        disable_hub()


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class VoyaVslAdapter(ExternalAdapter):
    """Adapter for the VOYA_VSL keypoint-sequence dataset.

    Parameters
    ----------
    repo_id:
        Hugging Face dataset repository ID. Defaults to the canonical
        ``Kateht/VOYA_VSL``; override when staging a fork.
    split:
        Hugging Face dataset split to load. Defaults to ``"train"``.
    keypoint_schema:
        Logical schema name recorded on every emitted sample
        (Requirement 2.6). Defaults to ``"voya_vsl_default"`` because the
        upstream dataset card does not commit to a named schema; callers
        with concrete information may override.
    datasets_module:
        Injection seam for tests. Defaults to ``None`` and is resolved
        lazily via :func:`importlib.import_module` so that environments
        without the optional ``datasets`` dependency installed can still
        ``import vsl.ingestion.adapters.voya_vsl``.

    Notes
    -----
    The adapter sets :attr:`name`, :attr:`source_url`, and
    :attr:`access_date` per the base contract. ``access_date`` is
    populated on a successful :meth:`stage` call as an ISO-8601 UTC
    timestamp (Requirement 2.1).
    """

    name: str = "voya_vsl"
    source_url: str = "https://huggingface.co/datasets/Kateht/VOYA_VSL"

    def __init__(
        self,
        *,
        repo_id: str = "Kateht/VOYA_VSL",
        split: str = "train",
        keypoint_schema: str = "voya_vsl_default",
        target_labels_path: str | Path | None = None,
        datasets_module: Any | None = None,
        hf_api_factory: Any | None = None,
        hf_hub_download: Any | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.split = split
        self.keypoint_schema = keypoint_schema
        self.target_labels_path = Path(target_labels_path) if target_labels_path else None
        self._datasets_module = datasets_module
        self._hf_api_factory = hf_api_factory
        self._hf_hub_download = hf_hub_download
        # Populated by :meth:`stage`; consulted by :meth:`iter_samples`.
        self._staged_path: Path | None = None
        self._keypoint_dim: tuple[int, int] | None = None

    # ------------------------------------------------------------------
    # Stage
    # ------------------------------------------------------------------

    def stage(self, dest_dir: Path) -> StagedDataset:
        """Stage the VOYA_VSL dataset into ``dest_dir``.

        Calls :func:`datasets.load_dataset` (which handles HF cache resumes
        internally), then materializes each row to a per-sample NPZ +
        sidecar pair under ``dest_dir/keypoints/``. On re-invocation, when
        a prior ``staged.json`` records the same chunk hashes already
        present on disk, the materialization loop is a no-op
        (``datasets.load_dataset`` is also skipped).

        Parameters
        ----------
        dest_dir:
            Adapter-specific staging directory under ``external/voya_vsl/``.
            Created if missing. The HF cache lives under
            ``dest_dir / "hf_cache"`` so the staging directory is
            self-contained on the project's D: drive (Requirement 11.6).

        Returns
        -------
        StagedDataset
            Provenance record with per-NPZ content hashes.

        Raises
        ------
        RuntimeError
            If the dataset is empty or every row mismatches the first
            row's keypoint shape (no usable samples can be staged).
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        keypoints_dir = dest_dir / KEYPOINTS_SUBDIR
        keypoints_dir.mkdir(parents=True, exist_ok=True)
        staged_json_path = dest_dir / STAGED_JSON_NAME

        # ---- Idempotency check ------------------------------------------------
        prior_payload = self._read_staged_json(staged_json_path)
        if self._is_fully_staged(keypoints_dir, prior_payload):
            logger.info(
                "voya_vsl: staged.json hashes match on-disk NPZs under %s; "
                "skipping HF download and re-materialization",
                keypoints_dir,
            )
            keypoint_dim = tuple(prior_payload["keypoint_dim"])  # (K, D)
            access_date = str(prior_payload["access_date"])
            chunk_hashes = {
                str(k): str(v) for k, v in prior_payload["chunk_hashes"].items()
            }
            self.access_date = access_date
            self._staged_path = dest_dir
            self._keypoint_dim = (int(keypoint_dim[0]), int(keypoint_dim[1]))
            return StagedDataset(
                name=self.name,
                path=dest_dir,
                source_url=self.source_url,
                access_date=access_date,
                chunk_hashes=chunk_hashes,
            )

        # ---- HF download + per-sample materialization -------------------------
        datasets_module = self._resolve_datasets_module()
        _disable_hf_progress_bars(datasets_module)
        hf_cache_dir = dest_dir / "hf_cache"
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "voya_vsl: load_dataset(repo_id=%r, split=%r, cache_dir=%s)",
            self.repo_id,
            self.split,
            hf_cache_dir,
        )
        dataset = datasets_module.load_dataset(
            self.repo_id,
            split=self.split,
            cache_dir=str(hf_cache_dir),
        )

        keypoint_dim, sample_count, chunk_hashes = self._materialize_rows(
            dataset, keypoints_dir
        )

        if sample_count == 0:
            logger.info(
                "voya_vsl: load_dataset did not expose row-level keypoints; "
                "trying Hugging Face Merged/*.npz layout"
            )
            keypoint_dim, sample_count, chunk_hashes = self._materialize_hf_merged_npz(
                dataset=dataset,
                keypoints_dir=keypoints_dir,
                hf_cache_dir=hf_cache_dir,
            )

        if sample_count == 0:
            raise RuntimeError(
                f"voya_vsl: no usable samples staged from {self.repo_id} "
                f"split={self.split!r}; check upstream dataset shape"
            )

        access_date = _utcnow_iso()
        self._write_staged_json(
            staged_json_path,
            {
                "name": self.name,
                "source_url": self.source_url,
                "access_date": access_date,
                "repo_id": self.repo_id,
                "split": self.split,
                "keypoint_schema": self.keypoint_schema,
                "keypoint_dim": [int(keypoint_dim[0]), int(keypoint_dim[1])],
                "sample_count": sample_count,
                "chunk_hashes": chunk_hashes,
            },
        )

        self.access_date = access_date
        self._staged_path = dest_dir
        self._keypoint_dim = keypoint_dim

        return StagedDataset(
            name=self.name,
            path=dest_dir,
            source_url=self.source_url,
            access_date=access_date,
            chunk_hashes=chunk_hashes,
        )

    # ------------------------------------------------------------------
    # Stage helpers
    # ------------------------------------------------------------------

    def _materialize_rows(
        self,
        dataset: Iterable[dict[str, Any]],
        keypoints_dir: Path,
    ) -> tuple[tuple[int, int], int, dict[str, str]]:
        """Write one NPZ + sidecar per dataset row; return shape, count, hashes.

        Iteration order follows the Hugging Face dataset's natural order
        (which is itself deterministic). The first valid row pins the
        ``(K, D)`` shape; subsequent rows whose ``keypoints`` array does
        not match the pinned shape are logged and skipped (Requirement
        2.6 - one schema/dim per source).
        """
        keypoint_dim: tuple[int, int] | None = None
        chunk_hashes: dict[str, str] = {}
        seen_ids: set[str] = set()
        sample_count = 0

        for index, row in enumerate(dataset):
            sample_id = self._derive_sample_id(row, index, seen_ids)
            try:
                keypoints = _coerce_keypoints(row["keypoints"])
            except (KeyError, ValueError) as exc:
                logger.warning(
                    "voya_vsl: row %d has invalid 'keypoints' (%s); skipping",
                    index,
                    exc,
                )
                continue

            shape = (int(keypoints.shape[1]), int(keypoints.shape[2]))
            if keypoint_dim is None:
                keypoint_dim = shape
            elif shape != keypoint_dim:
                logger.warning(
                    "voya_vsl: row %d has keypoint shape %s; expected %s; "
                    "skipping",
                    index,
                    shape,
                    keypoint_dim,
                )
                continue

            try:
                confidence = _coerce_optional_array(
                    row.get("confidence"), dtype=np.dtype(np.float32), expected_ndim=2
                )
                timestamps = _coerce_optional_array(
                    row.get("timestamps"), dtype=np.dtype(np.float64), expected_ndim=1
                )
            except ValueError as exc:
                logger.warning(
                    "voya_vsl: row %d has malformed optional array (%s); skipping",
                    index,
                    exc,
                )
                continue

            if confidence is not None and confidence.shape != (
                keypoints.shape[0],
                keypoints.shape[1],
            ):
                logger.warning(
                    "voya_vsl: row %d confidence shape %s does not match "
                    "(T, K)=%s; skipping",
                    index,
                    confidence.shape,
                    (keypoints.shape[0], keypoints.shape[1]),
                )
                continue
            if timestamps is not None and timestamps.shape != (keypoints.shape[0],):
                logger.warning(
                    "voya_vsl: row %d timestamps shape %s does not match "
                    "(T,)=%s; skipping",
                    index,
                    timestamps.shape,
                    (keypoints.shape[0],),
                )
                continue

            label = str(row.get("label", "")).strip()
            signer_id = str(row.get("signer_id", "")).strip() or DEFAULT_SIGNER_ID

            npz_path = keypoints_dir / f"{sample_id}.npz"
            sidecar_path = keypoints_dir / f"{sample_id}.meta.json"
            self._write_npz(npz_path, keypoints, confidence, timestamps)
            self._write_sidecar(
                sidecar_path,
                {
                    "sample_id": sample_id,
                    "label": label,
                    "signer_id": signer_id,
                    "row_index": index,
                    "keypoint_schema": self.keypoint_schema,
                    "keypoint_dim": [int(keypoint_dim[0]), int(keypoint_dim[1])],
                },
            )

            chunk_hashes[npz_path.name] = _xxh3_64_file(npz_path)
            sample_count += 1

        if keypoint_dim is None:
            # Either an empty dataset, or every row was invalid. Caller
            # converts this to a RuntimeError so the partial-state
            # ``staged.json`` policy from design Risks and Mitigations is
            # honored without lying about a usable shape.
            keypoint_dim = (0, 0)

        return keypoint_dim, sample_count, chunk_hashes

    def _materialize_hf_merged_npz(
        self,
        *,
        dataset: Any,
        keypoints_dir: Path,
        hf_cache_dir: Path,
    ) -> tuple[tuple[int, int], int, dict[str, str]]:
        """Materialize VOYA's current ``Merged/class_*.npz`` repository layout.

        The public repository includes ``dataset.py`` describing samples as
        ``sequences`` with shape ``(60, 1605)`` and integer ``labels``, but the
        Hub's generic ``load_dataset`` path currently loads ``labels.json`` as a
        single row. This fallback downloads the actual NPZ files listed under
        ``Merged/`` and converts each sequence to the adapter's standard
        ``(T, K, D)`` keypoint NPZ contract.
        """
        label_map = self._extract_label_map(dataset)
        if not label_map:
            logger.warning(
                "voya_vsl: could not extract labels.json mapping from loaded dataset"
            )
        target_labels = self._load_target_labels()

        api_factory, hf_download = self._resolve_hf_helpers()
        api = api_factory()
        repo_files = api.list_repo_files(self.repo_id, repo_type="dataset")
        npz_files = sorted(
            f
            for f in repo_files
            if f.startswith("Merged/") and f.lower().endswith(".npz")
        )
        if target_labels is not None:
            before_count = len(npz_files)
            npz_files = [
                f
                for f in npz_files
                if self._repo_file_label(f, label_map) in target_labels
            ]
            logger.info(
                "voya_vsl: target vocab filter kept %d/%d Merged NPZ file(s)",
                len(npz_files),
                before_count,
            )
        if not npz_files:
            logger.warning("voya_vsl: no Merged/*.npz files found in %s", self.repo_id)
            return (0, 0), 0, {}

        keypoint_dim: tuple[int, int] | None = None
        chunk_hashes: dict[str, str] = {}
        sample_count = 0

        for repo_file in npz_files:
            local_file = Path(
                hf_download(
                    repo_id=self.repo_id,
                    filename=repo_file,
                    repo_type="dataset",
                    cache_dir=str(hf_cache_dir),
                )
            )
            try:
                with np.load(local_file, allow_pickle=False) as loaded:
                    sequences = np.asarray(loaded["sequences"], dtype=np.float32)
                    labels = np.asarray(loaded["labels"])
            except (KeyError, OSError, ValueError) as exc:
                logger.warning("voya_vsl: invalid NPZ %s (%s); skipping", repo_file, exc)
                continue
            finally:
                self._remove_downloaded_cache_file(local_file, hf_cache_dir)

            if sequences.ndim not in (3, 4):
                logger.warning(
                    "voya_vsl: %s sequences must be 3-D or 4-D; got %s; skipping",
                    repo_file,
                    sequences.shape,
                )
                continue
            if labels.ndim == 0:
                labels = np.full((sequences.shape[0],), int(labels), dtype=np.int32)
            if labels.shape[0] != sequences.shape[0]:
                logger.warning(
                    "voya_vsl: %s labels length %s does not match sequence count %s; skipping",
                    repo_file,
                    labels.shape,
                    sequences.shape[0],
                )
                continue

            for index, (sequence, label_value) in enumerate(zip(sequences, labels, strict=True)):
                try:
                    keypoints = self._coerce_sequence_keypoints(sequence)
                except ValueError as exc:
                    logger.warning(
                        "voya_vsl: %s row %d has invalid sequence (%s); skipping",
                        repo_file,
                        index,
                        exc,
                    )
                    continue

                shape = (int(keypoints.shape[1]), int(keypoints.shape[2]))
                if keypoint_dim is None:
                    keypoint_dim = shape
                elif shape != keypoint_dim:
                    logger.warning(
                        "voya_vsl: %s row %d has keypoint shape %s; expected %s; skipping",
                        repo_file,
                        index,
                        shape,
                        keypoint_dim,
                    )
                    continue

                label_int = int(label_value)
                label_key = f"class_{label_int:04d}"
                label = str(label_map.get(label_key, label_key)).strip()
                sample_id = _safe_sample_id(
                    f"{Path(repo_file).stem}_{index:06d}",
                    sample_count,
                )
                npz_path = keypoints_dir / f"{sample_id}.npz"
                sidecar_path = keypoints_dir / f"{sample_id}.meta.json"
                self._write_npz(npz_path, keypoints, confidence=None, timestamps=None)
                self._write_sidecar(
                    sidecar_path,
                    {
                        "sample_id": sample_id,
                        "label": label,
                        "signer_id": DEFAULT_SIGNER_ID,
                        "row_index": sample_count,
                        "source_file": repo_file,
                        "source_label_id": label_int,
                        "keypoint_schema": self.keypoint_schema,
                        "keypoint_dim": [int(keypoint_dim[0]), int(keypoint_dim[1])],
                    },
                )
                chunk_hashes[npz_path.name] = _xxh3_64_file(npz_path)
                sample_count += 1

        if keypoint_dim is None:
            keypoint_dim = (0, 0)
        return keypoint_dim, sample_count, chunk_hashes

    @staticmethod
    def _remove_downloaded_cache_file(local_file: Path, cache_dir: Path) -> None:
        """Best-effort cleanup of HF cache blobs after a class file is loaded."""
        try:
            resolved_file = local_file.resolve()
            resolved_cache = cache_dir.resolve()
        except OSError:
            return
        if not str(resolved_file).startswith(
            str(resolved_cache),  # pragma: no branch - simple safety guard
        ):
            return
        try:
            resolved_file.unlink(missing_ok=True)
        except OSError as exc:
            logger.debug("voya_vsl: could not remove cache file %s (%s)", resolved_file, exc)

    @staticmethod
    def _repo_file_label(repo_file: str, label_map: dict[str, str]) -> str:
        """Return normalized canonical-ish label for a ``Merged/class_XXXX.npz`` file."""
        class_key = Path(repo_file).stem
        raw = label_map.get(class_key, class_key)
        return _normalize_for_target(raw)

    def _load_target_labels(self) -> set[str] | None:
        """Load normalized target labels from a local manifest parquet when configured."""
        if self.target_labels_path is None:
            return None
        path = self.target_labels_path
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            logger.warning("voya_vsl: target_labels_path %s does not exist", path)
            return None
        import pandas as pd

        frame = pd.read_parquet(path)
        if "label_normalized" in frame.columns:
            values = frame["label_normalized"].dropna().astype(str)
        elif "label" in frame.columns:
            values = frame["label"].dropna().astype(str).map(_normalize_for_target)
        else:
            logger.warning(
                "voya_vsl: target_labels_path %s has no label_normalized/label column",
                path,
            )
            return None
        return set(values)

    @staticmethod
    def _coerce_sequence_keypoints(sequence: np.ndarray) -> np.ndarray:
        """Convert VOYA ``sequences`` rows to ``(T, K, D)`` float32 arrays."""
        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[1] % 3 != 0:
                raise ValueError(
                    f"flattened keypoint feature dimension must be divisible by 3; "
                    f"got shape={arr.shape!r}"
                )
            arr = arr.reshape(arr.shape[0], arr.shape[1] // 3, 3)
        elif arr.ndim != 3:
            raise ValueError(f"expected 2-D or 3-D sequence, got shape={arr.shape!r}")
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _extract_label_map(dataset: Any) -> dict[str, str]:
        """Extract ``class_XXXX -> label`` mapping from a loaded labels row."""
        try:
            if len(dataset) < 1:
                return {}
            row = dataset[0]
        except (TypeError, KeyError, IndexError):
            return {}
        if not isinstance(row, dict):
            return {}
        labels: dict[str, str] = {}
        for key, value in row.items():
            if isinstance(key, str) and key.startswith("class_"):
                labels[key] = str(value)
        return labels

    def _resolve_hf_helpers(self) -> tuple[Any, Any]:
        """Resolve Hugging Face Hub helpers, with test injection support."""
        api_factory = self._hf_api_factory
        hf_download = self._hf_hub_download
        if api_factory is None or hf_download is None:
            hub_module = importlib.import_module("huggingface_hub")
            if api_factory is None:
                api_factory = getattr(hub_module, "HfApi")
            if hf_download is None:
                hf_download = getattr(hub_module, "hf_hub_download")
        return api_factory, hf_download

    def _derive_sample_id(
        self,
        row: dict[str, Any],
        index: int,
        seen: set[str],
    ) -> str:
        """Return a unique, filesystem-safe sample ID for ``row``.

        Preference order: explicit ``id`` / ``sample_id`` / ``video_id``
        column, then ``signer_id`` + index, then index alone. Collisions
        are disambiguated by appending ``__{index}``.
        """
        for key in ("sample_id", "id", "video_id", "filename"):
            if key in row and row[key] not in (None, ""):
                base = _safe_sample_id(row[key], index)
                break
        else:
            signer_part = _safe_sample_id(row.get("signer_id"), index)
            base = f"{signer_part}_{index:06d}"

        candidate = base
        if candidate in seen:
            candidate = f"{base}__{index}"
        seen.add(candidate)
        return candidate

    @staticmethod
    def _write_npz(
        path: Path,
        keypoints: np.ndarray,
        confidence: np.ndarray | None,
        timestamps: np.ndarray | None,
    ) -> None:
        """Atomically write the per-sample NPZ.

        Writes to ``{path}.tmp`` then renames so a crashed run leaves
        either the previous good file or no file at all (the
        idempotency check then re-materializes the missing sample).
        """
        arrays: dict[str, np.ndarray] = {"keypoints": keypoints}
        if confidence is not None:
            arrays["confidence"] = confidence
        if timestamps is not None:
            arrays["timestamps"] = timestamps
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as handle:
            # VOYA's current HF layout stores many samples in large class
            # archives. Compress per-sample files while materializing so a
            # full ingest can fit on the project drive.
            np.savez_compressed(handle, **arrays)
        tmp.replace(path)

    @staticmethod
    def _write_sidecar(path: Path, payload: dict[str, Any]) -> None:
        """Atomically write the per-sample sidecar JSON."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def _read_staged_json(path: Path) -> dict[str, Any]:
        """Load existing ``staged.json``; return ``{}`` if absent or malformed."""
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning(
                "voya_vsl: staged.json at %s is malformed; re-staging from scratch",
                path,
            )
            return {}
        if not isinstance(payload, dict):
            return {}
        return payload

    @staticmethod
    def _write_staged_json(path: Path, payload: dict[str, Any]) -> None:
        """Atomically write ``staged.json`` (write to ``.tmp`` then rename)."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def _is_fully_staged(keypoints_dir: Path, prior_payload: dict[str, Any]) -> bool:
        """Return ``True`` iff every recorded NPZ is present and unchanged."""
        if not prior_payload:
            return False
        chunk_hashes = prior_payload.get("chunk_hashes")
        if not isinstance(chunk_hashes, dict) or not chunk_hashes:
            return False
        keypoint_dim = prior_payload.get("keypoint_dim")
        if (
            not isinstance(keypoint_dim, (list, tuple))
            or len(keypoint_dim) != 2
        ):
            return False
        if "access_date" not in prior_payload:
            return False
        for filename, expected in chunk_hashes.items():
            file_path = keypoints_dir / filename
            if not file_path.exists() or not file_path.is_file():
                return False
            if _xxh3_64_file(file_path) != expected:
                return False
        return True

    def _resolve_datasets_module(self) -> Any:
        """Lazily import ``datasets`` unless one was injected."""
        if self._datasets_module is not None:
            return self._datasets_module
        # Imported lazily so that environments without the optional
        # ``datasets`` dependency installed can still ``import``
        # ``vsl.ingestion.adapters.voya_vsl`` for unit tests that inject
        # a fake module.
        module = importlib.import_module("datasets")
        self._datasets_module = module
        return module

    # ------------------------------------------------------------------
    # Sample iteration
    # ------------------------------------------------------------------

    def iter_samples(self) -> Iterable[ExternalSample]:
        """Yield one :class:`ExternalSample` per staged keypoint sample.

        Iteration order is the lexicographic order of the staged NPZ
        filenames so the merged-manifest writer produces a deterministic
        ``sample_id`` sequence across runs (Requirement 5.5
        reproducibility).

        Each emitted sample carries ``modality="keypoint"``,
        ``video_path=None``, ``mapped_label=None`` (alias-table mapping
        is applied downstream by the merged-manifest pipeline), and the
        per-source ``keypoint_schema`` / ``keypoint_dim`` recorded by
        :meth:`stage`.

        Raises
        ------
        RuntimeError
            If :meth:`stage` has not been called.
        """
        if self._staged_path is None or self._keypoint_dim is None:
            raise RuntimeError(
                "voya_vsl: stage() must be called before iter_samples()"
            )

        keypoints_dir = self._staged_path / KEYPOINTS_SUBDIR
        if not keypoints_dir.is_dir():
            raise RuntimeError(
                f"voya_vsl: keypoints directory {keypoints_dir} is missing; "
                "stage() may have failed mid-run"
            )

        npz_paths = sorted(
            (p for p in keypoints_dir.iterdir() if p.is_file() and p.suffix == ".npz"),
            key=lambda p: p.name,
        )
        for npz_path in npz_paths:
            sidecar_path = npz_path.with_suffix(".meta.json")
            if not sidecar_path.exists():
                logger.warning(
                    "voya_vsl: NPZ %s has no sidecar JSON; skipping",
                    npz_path,
                )
                continue
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "voya_vsl: sidecar %s is malformed (%s); skipping",
                    sidecar_path,
                    exc,
                )
                continue

            sample_id = npz_path.stem
            label = str(sidecar.get("label", "")).strip()
            signer_id = str(sidecar.get("signer_id", "")).strip() or DEFAULT_SIGNER_ID
            yield ExternalSample(
                external_id=f"{self.name}/{sample_id}",
                original_label=label,
                # Alias-table mapping happens in the merged-manifest
                # pipeline (Requirement 2.3); the adapter signals
                # "unmapped" with ``None``.
                mapped_label=None,
                signer_id=signer_id,
                modality="keypoint",
                video_path=None,
                keypoint_path=npz_path,
                keypoint_schema=self.keypoint_schema,
                keypoint_dim=self._keypoint_dim,
            )
