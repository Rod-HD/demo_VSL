"""VSL400 adapter (Zenodo-hosted Vietnamese Sign Language video dataset).

VSL400 is the external Vietnamese Sign Language dataset hosted at
https://zenodo.org/records/17943574 with **400 classes**, **28 signers**,
and three camera views per sign. It is one of the four external sources
called out by Requirement 2 (Multi-VSL, VSL400, VOYA_VSL, QIPEDC) and
contributes additional video material for the merged manifest used by
Phase 2 transfer learning (design Component 7 - Transfer learning).

This module implements :class:`Vsl400Adapter`, a concrete subclass of
:class:`vsl.ingestion.adapters.base.ExternalAdapter`. The adapter is
**idempotent and resumable** per design Component 2:

* :meth:`Vsl400Adapter.stage` calls the Zenodo records API
  (``{zenodo_api_base}/{record_id}``) to discover the file list, streams
  each file to ``dest_dir/{key}`` with **resumable** semantics (skip when
  the on-disk size and Zenodo MD5 checksum match the API record), unzips
  any ``.zip`` artifact to ``dest_dir/extracted/{stem}/``, and records the
  Zenodo license metadata (``metadata.license.id`` and
  ``metadata.license.url``) in ``staged.json`` so downstream provenance is
  preserved.
* The download path uses :func:`urllib.request.urlopen` (injectable for
  tests) rather than a third-party HTTP client so the adapter has no
  dependency surface beyond the standard library.
* :meth:`Vsl400Adapter.iter_samples` walks ``dest_dir/extracted/`` for
  video files and yields one :class:`ExternalSample` per sample, with
  ``mapped_label=None`` left for the downstream alias-table mapping
  (Requirement 2.3).

The adapter does **not** invoke the actual download from any test path;
tests inject a fake ``urlopen`` that returns the API JSON envelope and
file bytes synthetically. The "real" download is gated behind the
optional Phase 2 task 3.11.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import xxhash

from vsl.ingestion.adapters.base import ExternalAdapter, ExternalSample, StagedDataset

__all__ = [
    "Vsl400Adapter",
    "VIDEO_EXTENSIONS",
    "STAGED_JSON_NAME",
    "EXTRACTED_DIRNAME",
    "KNOWN_VIEW_NAMES",
]

logger = logging.getLogger(__name__)


#: Lowercase video file extensions recognised by :meth:`iter_samples`.
#: ``.mp4`` is the dominant VSL400 container; the others cover possible
#: re-encodes we may encounter in mirrored copies.
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv"})

#: Sidecar filename recording the staging provenance + per-file hashes.
STAGED_JSON_NAME: str = "staged.json"

#: Directory under the staging root holding extracted zip artifacts.
EXTRACTED_DIRNAME: str = "extracted"

#: Read chunk size for streaming downloads and hashing. 1 MiB amortizes
#: syscall overhead and keeps memory bounded for multi-GB archives.
_CHUNK_BYTES: int = 1 << 20  # 1 MiB

#: Heuristic set of directory names that look like camera-view labels.
#: When the top-level extracted directory matches one of these, the
#: adapter prefers the ``{view}/{label}/{signer}.mp4`` layout over the
#: ``{label}/{signer}/{view}.mp4`` default.
KNOWN_VIEW_NAMES: frozenset[str] = frozenset(
    {
        "front",
        "frontal",
        "side",
        "lateral",
        "top",
        "left",
        "right",
        "view_1",
        "view_2",
        "view_3",
        "view1",
        "view2",
        "view3",
        "cam_1",
        "cam_2",
        "cam_3",
        "cam1",
        "cam2",
        "cam3",
        "f",
        "s",
        "t",
    }
)


def _utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string with second resolution."""
    return _dt.datetime.now(tz=_dt.timezone.utc).replace(microsecond=0).isoformat()


def _xxh3_64_file(path: Path) -> str:
    """Return the lowercase hex ``xxh3_64`` digest of the file at ``path``."""
    hasher = xxhash.xxh3_64()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _md5_file(path: Path) -> str:
    """Return the lowercase hex MD5 digest of the file at ``path``.

    Used to verify Zenodo's ``checksum`` field, which is published as
    ``md5:<hex>`` in the records API.
    """
    hasher = hashlib.md5()  # noqa: S324 - Zenodo API publishes md5; required for parity
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _parse_zenodo_md5(checksum: str | None) -> str | None:
    """Return the hex MD5 portion of a ``"md5:<hex>"`` Zenodo checksum string."""
    if not checksum:
        return None
    if not checksum.startswith("md5:"):
        return None
    return checksum.split(":", 1)[1].strip().lower() or None


class Vsl400Adapter(ExternalAdapter):
    """External adapter for the Zenodo-hosted VSL400 video dataset.

    Parameters
    ----------
    record_id:
        Zenodo record ID. Defaults to ``"17943574"`` (the canonical VSL400
        release at the time of writing).
    zenodo_api_base:
        Base URL for the Zenodo records API. Defaults to
        ``"https://zenodo.org/api/records"``; tests override this to point
        at a mock server.
    urlopen:
        Injection seam for tests. Defaults to
        :func:`urllib.request.urlopen` and is invoked once per file
        download (and once for the API call). The callable must accept a
        URL string and return a context-manager file-like object whose
        ``read(size)`` returns bytes.

    Attributes
    ----------
    name:
        Logical adapter name ``"vsl400"`` used by the merged-manifest
        writer.
    source_url:
        Canonical Zenodo record URL recorded for provenance
        (Requirement 2.1).
    access_date:
        ISO-8601 UTC timestamp set by :meth:`stage` on completion.
    """

    name: str = "vsl400"
    source_url: str = "https://zenodo.org/records/17943574"

    def __init__(
        self,
        *,
        record_id: str = "17943574",
        zenodo_api_base: str = "https://zenodo.org/api/records",
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self.record_id = record_id
        self.zenodo_api_base = zenodo_api_base.rstrip("/")
        # Indirection so tests can inject a fake urlopen without
        # monkey-patching :mod:`urllib.request` globally.
        self._urlopen: Callable[..., Any] = urlopen or urllib.request.urlopen

        self._staged_path: Path | None = None
        # Populated by stage() so iter_samples() and downstream
        # provenance writers can see the license without re-reading
        # ``staged.json``.
        self.license_id: str | None = None
        self.license_url: str | None = None

    # ------------------------------------------------------------------
    # Stage
    # ------------------------------------------------------------------

    def stage(self, dest_dir: Path) -> StagedDataset:
        """Idempotently materialize VSL400 under ``dest_dir``.

        On the first call, the adapter hits the Zenodo records API at
        ``{zenodo_api_base}/{record_id}``, downloads each file referenced
        by ``files[].links.self`` to ``dest_dir/{key}`` (skipping any file
        whose existing size and MD5 already match the API record), and
        extracts every ``.zip`` artifact to
        ``dest_dir/extracted/{stem}/``. On subsequent calls the recorded
        per-file ``xxh3_64`` digests in ``staged.json`` are validated; if
        every file is present and unchanged, the API call is **skipped
        entirely** and no further work is done beyond returning the
        cached :class:`StagedDataset`.

        Parameters
        ----------
        dest_dir:
            Adapter-specific staging directory under ``external/vsl400/``.
            Created if missing.

        Returns
        -------
        StagedDataset
            Provenance record with per-file content hashes.

        Raises
        ------
        RuntimeError
            When the API call fails or the downloaded zip is malformed.
            A partial ``staged.json`` is left on disk in either case so a
            later run can resume (design Risks and Mitigations).
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        staged_json_path = dest_dir / STAGED_JSON_NAME

        # ----- Idempotency short-circuit ------------------------------
        prior = self._read_staged_json(staged_json_path)
        if prior and self._is_fully_staged(dest_dir, prior.get("chunk_hashes", {})):
            logger.info(
                "Vsl400Adapter: staged.json hashes match on-disk files; "
                "skipping API call and download for %s",
                dest_dir,
            )
            self.access_date = str(prior.get("access_date") or _utcnow_iso())
            self.license_id = prior.get("license_id")
            self.license_url = prior.get("license_url")
            self._staged_path = dest_dir
            return StagedDataset(
                name=self.name,
                path=dest_dir,
                source_url=self.source_url,
                access_date=self.access_date,
                chunk_hashes={
                    str(k): str(v) for k, v in prior.get("chunk_hashes", {}).items()
                },
            )

        # ----- Discover file list via Zenodo API ----------------------
        api_url = f"{self.zenodo_api_base}/{self.record_id}"
        logger.info("Vsl400Adapter: fetching record metadata from %s", api_url)
        try:
            api_payload = self._fetch_json(api_url)
        except Exception as exc:  # noqa: BLE001 - re-raise with context
            raise RuntimeError(
                f"Vsl400Adapter: failed to fetch Zenodo record "
                f"{self.record_id} from {api_url}: {exc!r}"
            ) from exc

        files = api_payload.get("files") or []
        if not isinstance(files, list) or not files:
            raise RuntimeError(
                f"Vsl400Adapter: Zenodo record {self.record_id} returned no "
                f"'files' entries; payload keys={list(api_payload.keys())!r}"
            )

        license_meta = (api_payload.get("metadata") or {}).get("license") or {}
        license_id = license_meta.get("id")
        license_url = license_meta.get("url")

        # ----- Download each file with resumable semantics -------------
        file_list: list[dict[str, Any]] = []
        for entry in files:
            file_record = self._download_file(dest_dir, entry)
            file_list.append(file_record)

        # ----- Extract zip archives -----------------------------------
        extractions: list[dict[str, str]] = []
        extracted_root = dest_dir / EXTRACTED_DIRNAME
        for record in file_list:
            local_path = dest_dir / record["key"]
            if local_path.suffix.lower() != ".zip":
                continue
            extract_target = extracted_root / local_path.stem
            try:
                self._extract_zip(local_path, extract_target)
            except zipfile.BadZipFile as exc:
                raise RuntimeError(
                    f"Vsl400Adapter: file {local_path} is not a valid zip: {exc}"
                ) from exc
            extractions.append(
                {
                    "archive": record["key"],
                    "extract_dir": extract_target.relative_to(dest_dir).as_posix(),
                }
            )

        # ----- Compute xxh3_64 chunk hashes for every staged file -----
        chunk_hashes = self._compute_chunk_hashes(dest_dir)

        access_date = _utcnow_iso()
        staged_meta: dict[str, Any] = {
            "name": self.name,
            "source_url": self.source_url,
            "access_date": access_date,
            "record_id": self.record_id,
            "license_id": license_id,
            "license_url": license_url,
            "file_list": file_list,
            "extractions": extractions,
            "chunk_hashes": chunk_hashes,
        }
        self._write_staged_json(staged_json_path, staged_meta)

        self.access_date = access_date
        self.license_id = license_id
        self.license_url = license_url
        self._staged_path = dest_dir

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

    def _fetch_json(self, url: str) -> dict[str, Any]:
        """Open ``url`` via the injected urlopen and decode JSON."""
        with self._urlopen(url) as response:
            data = response.read()
        if isinstance(data, bytes):
            text = data.decode("utf-8")
        else:
            text = str(data)
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Vsl400Adapter: API response from {url} is not a JSON object"
            )
        return payload

    def _download_file(self, dest_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
        """Download one Zenodo file entry into ``dest_dir`` with resume support.

        Parameters
        ----------
        dest_dir:
            Staging directory.
        entry:
            One element of the Zenodo records API ``files`` array. We read
            ``key``, ``size``, ``checksum`` and ``links.self``.

        Returns
        -------
        dict
            A serializable record describing the staged file (key, size,
            checksum, source URL).
        """
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            raise RuntimeError(
                f"Vsl400Adapter: Zenodo file entry is missing 'key': {entry!r}"
            )

        links = entry.get("links") or {}
        url = links.get("self")
        if not isinstance(url, str) or not url:
            raise RuntimeError(
                f"Vsl400Adapter: Zenodo file entry {key!r} is missing 'links.self'"
            )

        expected_size_raw = entry.get("size")
        try:
            expected_size = int(expected_size_raw) if expected_size_raw is not None else None
        except (TypeError, ValueError):
            expected_size = None

        expected_md5 = _parse_zenodo_md5(entry.get("checksum"))

        local_path = dest_dir / key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")

        if self._can_skip_download(local_path, expected_size, expected_md5):
            logger.info(
                "Vsl400Adapter: %s already present (size=%s, md5 matches); "
                "skipping download",
                key,
                expected_size,
            )
        elif self._can_skip_download(tmp_path, expected_size, expected_md5):
            logger.info(
                "Vsl400Adapter: %s.part already matches expected size/md5; "
                "promoting to final path",
                key,
            )
            self._replace_with_retry(tmp_path, local_path)
        else:
            logger.info("Vsl400Adapter: downloading %s -> %s", url, local_path)
            self._stream_download(url, local_path)

            # After download, validate against the expected MD5 when the
            # API published one. A mismatch indicates a corrupted transfer
            # and is fatal; the partial file stays on disk so the next
            # invocation can re-attempt.
            if expected_md5 is not None:
                actual_md5 = _md5_file(local_path)
                if actual_md5 != expected_md5:
                    raise RuntimeError(
                        f"Vsl400Adapter: MD5 mismatch for {key} after download "
                        f"(expected {expected_md5}, got {actual_md5})"
                    )

        return {
            "key": key,
            "size": expected_size,
            "checksum": entry.get("checksum"),
            "source_url": url,
        }

    @staticmethod
    def _can_skip_download(
        local_path: Path,
        expected_size: int | None,
        expected_md5: str | None,
    ) -> bool:
        """Return True iff a file already on disk matches the API record."""
        if not local_path.exists() or not local_path.is_file():
            return False
        if expected_size is not None and local_path.stat().st_size != expected_size:
            return False
        if expected_md5 is not None:
            try:
                if _md5_file(local_path) != expected_md5:
                    return False
            except OSError:
                return False
        return True

    def _stream_download(self, url: str, local_path: Path) -> None:
        """Stream the URL body to ``local_path`` in 1 MiB chunks.

        We write to ``{local_path}.part`` and rename on success so a
        crashed download never leaves a partially-written file at the
        canonical name (which the resume check would then mistake for a
        complete download).
        """
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        try:
            with self._urlopen(url) as response, tmp_path.open("wb") as out:
                while True:
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
            self._replace_with_retry(tmp_path, local_path)
        except Exception:
            # Leave the .part on disk so the next invocation can resume
            # bytes-by-bytes if it wants; the next call will re-attempt
            # the full download since we don't currently emit a Range
            # header.
            raise

    @staticmethod
    def _replace_with_retry(tmp_path: Path, local_path: Path) -> None:
        """Replace ``local_path`` with ``tmp_path``, retrying transient Windows locks."""
        last_exc: PermissionError | None = None
        for attempt in range(8):
            try:
                tmp_path.replace(local_path)
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.25 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _extract_zip(zip_path: Path, target_dir: Path) -> None:
        """Extract ``zip_path`` into ``target_dir`` (created if missing)."""
        target_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Vsl400Adapter: extracting %s -> %s", zip_path, target_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Guard against zip-slip: refuse any member whose resolved
            # destination escapes ``target_dir``.
            target_resolved = target_dir.resolve()
            for member in zf.namelist():
                member_path = (target_dir / member).resolve()
                try:
                    member_path.relative_to(target_resolved)
                except ValueError as exc:
                    raise RuntimeError(
                        f"Vsl400Adapter: zip member {member!r} in {zip_path} "
                        f"escapes target dir {target_dir}"
                    ) from exc
            zf.extractall(target_dir)

    # ------------------------------------------------------------------
    # staged.json helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_staged_json(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning(
                "Vsl400Adapter: staged.json at %s is malformed; re-staging", path
            )
            return {}

    @staticmethod
    def _write_staged_json(path: Path, payload: dict[str, Any]) -> None:
        """Atomically write ``staged.json`` (write to ``.tmp`` then rename)."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def _is_fully_staged(dest_dir: Path, prior_hashes: dict[str, Any]) -> bool:
        """Return True iff every file recorded in ``prior_hashes`` is unchanged."""
        if not prior_hashes:
            return False
        for rel, expected in prior_hashes.items():
            file_path = dest_dir / rel
            if not file_path.exists() or not file_path.is_file():
                return False
            if _xxh3_64_file(file_path) != str(expected):
                return False
        return True

    @staticmethod
    def _compute_chunk_hashes(dest_dir: Path) -> dict[str, str]:
        """Hash every regular file under ``dest_dir`` (except staged.json itself)."""
        chunk_hashes: dict[str, str] = {}
        for path in sorted(dest_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.name == STAGED_JSON_NAME and path.parent == dest_dir:
                continue
            rel = path.relative_to(dest_dir).as_posix()
            chunk_hashes[rel] = _xxh3_64_file(path)
        return chunk_hashes

    # ------------------------------------------------------------------
    # Iterate
    # ------------------------------------------------------------------

    def iter_samples(self) -> Iterable[ExternalSample]:
        """Yield one :class:`ExternalSample` per staged video.

        The adapter walks ``dest_dir/extracted/`` for video files in
        deterministic lexicographic order. VSL400 ships **3 views per
        sign**, so the adapter tries the following layouts in order and
        logs which one was selected:

        1. ``{label}/{signer}/{view}.mp4`` - default; label at top level.
        2. ``{view}/{label}/{signer}.mp4`` - selected when the top-level
           extracted directories are dominated by known view names.
        3. Fallback: deepest non-root directory used as the label, file
           stem used as the signer (mirrors the QIPEDC adapter heuristic
           for unstructured layouts).

        ``mapped_label`` is left as ``None``; the alias-table mapping and
        unmapped-sample policy are applied downstream by the merged-
        manifest pipeline (Requirement 2.3).

        Raises
        ------
        RuntimeError
            If :meth:`stage` has not been called and no staged path is
            otherwise configured.
        """
        if self._staged_path is None:
            raise RuntimeError(
                "Vsl400Adapter.iter_samples() requires a prior stage() call; "
                "no staged path is configured."
            )

        staged_root = self._staged_path
        extracted_root = staged_root / EXTRACTED_DIRNAME
        # If nothing was extracted (e.g. the dataset shipped raw videos),
        # fall back to walking ``staged_root`` directly. This is rare for
        # VSL400 but keeps the adapter robust.
        walk_root = extracted_root if extracted_root.exists() else staged_root
        # Zip files extract to ``extracted/{archive_stem}/``; when the
        # extracted tree has a single wrapper directory and no loose
        # files at the root, descend through it so the per-sample layout
        # parser sees the dataset's natural ``{label}/{signer}/{view}``
        # depth rather than the zip's stem.
        walk_root = self._descend_single_wrapper(walk_root)

        layout = self._select_layout(walk_root)
        logger.info("Vsl400Adapter: chosen layout for iter_samples = %s", layout)

        metadata_index = self._load_metadata_index(walk_root)

        for video_path in self._iter_video_paths(walk_root):
            rel_parts = video_path.relative_to(walk_root).parts
            metadata = self._metadata_for_video(video_path, metadata_index)
            if metadata is not None:
                label = str(metadata.get("gloss", "")).strip() or video_path.stem
                signer_id = str(metadata.get("signer_id", "")).strip()
                view = video_path.parent.name
            else:
                label, signer_id, view = self._parse_layout(rel_parts, layout, video_path)

            external_id = (
                f"{self.name}/" + video_path.relative_to(staged_root).as_posix()
            )
            yield ExternalSample(
                external_id=external_id,
                original_label=label,
                # Mapping into the 546-class vocabulary happens in the
                # merged-manifest pipeline via the alias table
                # (Requirement 2.2, 2.3).
                mapped_label=None,
                signer_id=signer_id if signer_id else "vsl400_unknown",
                modality="video",
                video_path=video_path,
            )
            # ``view`` is captured for logs but not part of the
            # ExternalSample contract; downstream stages can re-derive it
            # from ``video_path`` when needed.
            del view

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _descend_single_wrapper(root: Path, *, max_depth: int = 4) -> Path:
        """Descend through any single-subdirectory wrapper(s) under ``root``.

        VSL400 zip artifacts typically extract to
        ``extracted/{stem}/{label}/{signer}/{view}.mp4``; descending
        through the ``{stem}`` wrapper lets the per-sample layout parser
        see the dataset's natural three-level depth. The traversal stops
        as soon as the current directory contains either a regular file
        or more than one entry, and is bounded by ``max_depth`` to
        prevent runaway descent.
        """
        current = root
        for _ in range(max_depth):
            if not current.is_dir():
                return current
            entries = [p for p in current.iterdir() if p.name != STAGED_JSON_NAME]
            # If there are loose files at this level, this is the
            # dataset root.
            if any(p.is_file() for p in entries):
                return current
            subdirs = [p for p in entries if p.is_dir()]
            if len(subdirs) != 1:
                return current
            current = subdirs[0]
        return current

    @staticmethod
    def _iter_video_paths(walk_root: Path) -> Iterator[Path]:
        """Yield every video file under ``walk_root`` in deterministic order."""
        if not walk_root.exists():
            return
        candidates = [
            p
            for p in walk_root.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ]
        candidates.sort(key=lambda p: p.as_posix())
        yield from candidates

    @staticmethod
    def _load_metadata_index(walk_root: Path) -> dict[tuple[str, str], dict[str, Any]]:
        """Load VSL400 ``*_view.json`` metadata by ``(view_dir, video_id)``.

        The real Zenodo archive stores videos as
        ``split_N/{front,left,right}_view/{video_id}.mp4`` and the labels in
        sibling JSON files such as ``front_view.json``. Prefer these metadata
        labels over directory heuristics so only real glosses flow into the
        alias/vocab filter.
        """
        index: dict[tuple[str, str], dict[str, Any]] = {}
        if not walk_root.exists():
            return index
        for json_path in sorted(walk_root.rglob("*.json")):
            view_name = json_path.stem
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, list):
                continue
            for row in payload:
                if not isinstance(row, dict):
                    continue
                video_id = str(row.get("video_id", "")).strip()
                if not video_id:
                    continue
                index[(view_name, video_id)] = row
        return index

    @staticmethod
    def _metadata_for_video(
        video_path: Path,
        metadata_index: dict[tuple[str, str], dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Return metadata for ``video_path`` when a VSL400 JSON row exists."""
        return metadata_index.get((video_path.parent.name, video_path.stem))

    @staticmethod
    def _select_layout(walk_root: Path) -> str:
        """Return ``"label_first"`` or ``"view_first"`` based on directory names.

        The heuristic looks at the top-level directories under
        ``walk_root``: when a strict majority of them match a known view
        name (``front``, ``side``, ``view_1``, ``cam_2``, ...), we assume
        the dataset is organized as ``{view}/{label}/{signer}.mp4``;
        otherwise we default to ``{label}/{signer}/{view}.mp4`` which is
        the layout described by VSL400's Zenodo record.
        """
        if not walk_root.exists():
            return "label_first"
        top_dirs = [p.name for p in walk_root.iterdir() if p.is_dir()]
        if not top_dirs:
            return "label_first"
        view_hits = sum(1 for name in top_dirs if name.lower() in KNOWN_VIEW_NAMES)
        if view_hits * 2 > len(top_dirs):
            return "view_first"
        return "label_first"

    @staticmethod
    def _parse_layout(
        rel_parts: tuple[str, ...],
        layout: str,
        video_path: Path,
    ) -> tuple[str, str, str]:
        """Return ``(label, signer_id, view)`` for one video path.

        Permissive parser: tries the requested layout when the path has at
        least three components; otherwise falls back to the QIPEDC-style
        "deepest non-root dir as label" heuristic.
        """
        # Strip the file name.
        dirs = rel_parts[:-1]
        file_stem = video_path.stem

        if len(dirs) >= 2:
            if layout == "view_first":
                # {view}/{label}/{signer}.mp4 -> dirs == (view, label),
                # file stem == signer.
                view = dirs[0]
                label = dirs[1]
                signer = file_stem
                return label, signer, view
            # label_first: {label}/{signer}/{view}.mp4 -> dirs == (label,
            # signer), file stem == view.
            label = dirs[0]
            signer = dirs[1]
            view = file_stem
            return label, signer, view

        # Fallback: not enough directory levels to parse the canonical
        # VSL400 layout. Use the deepest non-root dir as the label and
        # treat the file stem as the signer/view ambiguously.
        if len(dirs) == 1:
            return dirs[0], file_stem, ""
        return file_stem, "", ""
