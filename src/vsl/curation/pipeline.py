"""Curation pipeline for the Nam-dialect 546-class target vocabulary.

This module is the entry point for design Component 1 ("Curation Pipeline")
and grows incrementally across Phase 1 tasks 2.4 - 2.10. Task 2.4
implements the **Nam + Chung-overlap filter** and the deterministic
``label_class_idx`` assignment; task 2.8 plugs in **deduplication** with
a removed-rows log; later tasks will plug in the missing-files report
(2.6), manifest emission (2.9), and CLI driver (2.10) on top of the same
module.

Public API (task 2.4):

* :func:`add_label_normalized` - ensure the ``label_normalized`` column is
  present, computing it from ``label`` via
  :func:`vsl.curation.normalize.normalize_label` when missing.
* :func:`build_nam_vocabulary` - the set of ``label_normalized`` values for
  rows where ``region == "Nam"``. This is the **canonical 546-class
  vocabulary** for the project.
* :func:`filter_nam_and_chung_overlap` - retain rows where
  ``region == "Nam"`` *or* (``region == "Chung"`` *and* ``label_normalized``
  is in the Nam vocabulary). All other regions (``"Bac"``, ``"Trung"``,
  unmapped Chung, ...) are dropped.
* :func:`assign_label_class_idx` - assign a deterministic ``label_class_idx``
  in ``[0, len(vocab))`` derived from the lexicographically sorted vocabulary.
  Stable across runs and across input row order.
* :func:`assert_vocab_size` - raise :class:`ValueError` when the vocabulary
  size does not match the expected count (default 546).

Public API (task 2.8):

* :func:`deduplicate` - drop duplicate rows on
  ``(label_normalized, signer_id, video_filename)`` keeping the first
  occurrence as canonical, and optionally write the removed rows to
  ``data/reports/dedup_log.csv``.

Design contract from ``design.md`` Component 1:

    Build the Nam target vocabulary as the set of ``label_normalized``
    values where ``region == "Nam"``. The vocabulary size must equal 546.
    Filter retained rows: keep ``region == "Nam"`` rows plus
    ``region == "Chung"`` rows whose ``label_normalized`` is in the Nam
    target vocabulary. Build the canonical class index: sort
    ``label_normalized`` lexicographically, assign
    ``label_class_idx in [0, 546)``. This index is the contract used by
    every downstream label-encoding step.

Note on the 547-vs-546 discrepancy: ``Dataset/label.xlsx`` carries 547 rows
where ``region == "Nam"`` but only 546 *unique* normalized labels (at least
two Nam rows share the same canonical label after NFC + ASCII-lowercase).
The vocabulary is therefore 546 even though the on-disk video count is 547.
The integration test in ``tests/unit/test_curation_pipeline.py`` pins this.

Validates: Requirements 1.2, 1.5.
Design: Component 1 Curation Pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import pandas as pd

from vsl.common.manifests import compute_manifest_hash, write_parquet
from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.curation.normalize import has_special_chars, normalize_label

__all__ = [
    "EXPECTED_NAM_VOCAB_SIZE",
    "NAM_REGION",
    "CHUNG_REGION",
    "DEDUP_KEY_COLUMNS",
    "DEFAULT_VIDEO_ROOT",
    "MANIFEST_SCHEMA_COLUMNS",
    "DEFAULT_SIGNER_ID",
    "DEFAULT_SOURCE_DATASET",
    "add_label_normalized",
    "build_nam_vocabulary",
    "filter_nam_and_chung_overlap",
    "assign_label_class_idx",
    "assert_vocab_size",
    "deduplicate",
    "resolve_video_paths",
    "emit_missing_files_report",
    "check_video_presence",
    "assert_class_coverage",
    "emit_curated_manifest",
]


_LOGGER = logging.getLogger(__name__)


#: The canonical Nam-dialect vocabulary size required by Requirement 1.5 and
#: the design contract. Frozen here so a regression in the upstream
#: spreadsheet surfaces as a loud :class:`ValueError` rather than a quiet
#: drift in downstream class indexing.
EXPECTED_NAM_VOCAB_SIZE: Final[int] = 546

#: The two region tags the filter cares about. ``Bac`` (Northern), ``Trung``
#: (Central), and any unmapped Chung rows are dropped by
#: :func:`filter_nam_and_chung_overlap`.
NAM_REGION: Final[str] = "Nam"
CHUNG_REGION: Final[str] = "Chung"

#: Canonical key columns for deduplication, per Requirement 1.4 / design
#: Component 1. ``signer_id`` is optional in the source spreadsheet; if it
#: is missing :func:`deduplicate` falls back to the remaining two columns
#: and documents the fallback in the removed-rows log.
DEDUP_KEY_COLUMNS: Final[tuple[str, ...]] = (
    "label_normalized",
    "signer_id",
    "video_filename",
)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def add_label_normalized(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with a ``label_normalized`` column.

    If the column already exists, the input is returned unchanged (no copy)
    so callers can chain helpers without paying for redundant copies. If the
    column is missing, it is computed by mapping
    :func:`vsl.curation.normalize.normalize_label` over the ``label`` column
    and a copy of ``df`` is returned with the new column appended.

    Parameters
    ----------
    df:
        Row-per-sample DataFrame; must expose a ``label`` column when
        ``label_normalized`` is absent.

    Returns
    -------
    pandas.DataFrame
        The same object when ``label_normalized`` was already present,
        otherwise a shallow copy of ``df`` with the new column appended.

    Raises
    ------
    ValueError
        If neither ``label_normalized`` nor ``label`` is present in ``df``.
    """
    if "label_normalized" in df.columns:
        return df
    if "label" not in df.columns:
        raise ValueError(
            "DataFrame must contain either 'label_normalized' or 'label' column; "
            f"found columns: {list(df.columns)}"
        )
    out = df.copy()
    # ``label`` may be ``object`` dtype carrying ``str`` already (per the
    # label_xlsx_parser contract), but coerce defensively for callers that
    # build DataFrames directly. ``map`` keeps the row order intact.
    out["label_normalized"] = out["label"].astype(str).map(normalize_label)
    return out


# ---------------------------------------------------------------------------
# Nam vocabulary + filter
# ---------------------------------------------------------------------------


def build_nam_vocabulary(df: pd.DataFrame) -> set[str]:
    """Return the set of ``label_normalized`` values for ``region == "Nam"``.

    The vocabulary is the **canonical 546-class target** for the project.
    Callers typically pair this with :func:`assert_vocab_size` to fail fast
    if the upstream spreadsheet has drifted from the expected count.

    Parameters
    ----------
    df:
        Row-per-sample DataFrame as produced by
        :func:`vsl.curation.label_xlsx_parser.parse_label_xlsx`. Must
        contain a ``region`` column and either ``label_normalized`` or
        ``label``.

    Returns
    -------
    set[str]
        The unique ``label_normalized`` values for Nam rows.

    Raises
    ------
    ValueError
        If ``region`` is missing, or if neither ``label_normalized`` nor
        ``label`` is present.
    """
    if "region" not in df.columns:
        raise ValueError(
            "DataFrame missing required 'region' column; "
            f"found columns: {list(df.columns)}"
        )
    df = add_label_normalized(df)
    nam_mask = df["region"] == NAM_REGION
    vocab = set(df.loc[nam_mask, "label_normalized"].unique())
    _LOGGER.info(
        "Built Nam vocabulary: %d unique label(s) from %d Nam row(s)",
        len(vocab),
        int(nam_mask.sum()),
    )
    return vocab


def filter_nam_and_chung_overlap(
    df: pd.DataFrame, nam_vocab: set[str]
) -> pd.DataFrame:
    """Retain Nam rows and Chung rows whose label is in the Nam vocabulary.

    Implements Requirement 1.2 / design Component 1: keep
    ``region == "Nam"`` rows plus ``region == "Chung"`` rows whose
    ``label_normalized`` is in ``nam_vocab``. Every other row (``"Bac"``,
    ``"Trung"``, blank, unmapped Chung) is dropped.

    The returned DataFrame is a fresh copy with a reset 0..N-1 integer index
    so downstream stages can safely use ``df.iloc`` and ``df.index``
    without worrying about gaps from the source spreadsheet.

    Parameters
    ----------
    df:
        Row-per-sample DataFrame. Must contain a ``region`` column and
        either ``label_normalized`` or ``label``.
    nam_vocab:
        The Nam vocabulary, typically returned by
        :func:`build_nam_vocabulary`.

    Returns
    -------
    pandas.DataFrame
        A copy of ``df`` filtered to the Nam + Chung-overlap rows, with
        ``label_normalized`` populated and the index reset.

    Raises
    ------
    ValueError
        If ``region`` is missing.
    """
    if "region" not in df.columns:
        raise ValueError(
            "DataFrame missing required 'region' column; "
            f"found columns: {list(df.columns)}"
        )
    df = add_label_normalized(df)

    is_nam = df["region"] == NAM_REGION
    is_chung_overlap = (df["region"] == CHUNG_REGION) & (
        df["label_normalized"].isin(nam_vocab)
    )
    mask = is_nam | is_chung_overlap

    out = df.loc[mask].reset_index(drop=True).copy()
    _LOGGER.info(
        "Filtered to Nam + Chung-overlap: %d row(s) retained "
        "(%d Nam + %d Chung-overlap) from %d input row(s)",
        len(out),
        int(is_nam.sum()),
        int(is_chung_overlap.sum()),
        len(df),
    )
    return out


# ---------------------------------------------------------------------------
# Class index assignment + vocabulary assertions
# ---------------------------------------------------------------------------


def assign_label_class_idx(df: pd.DataFrame, vocab: set[str]) -> pd.DataFrame:
    """Add a deterministic ``label_class_idx`` derived from sorted ``vocab``.

    The class index is computed as the position of each row's
    ``label_normalized`` in the lexicographically sorted ``vocab``. This
    ordering is **the contract** used by every downstream label encoder,
    and it is stable across runs because Python's ``sorted`` is a total
    order on strings.

    Parameters
    ----------
    df:
        Row-per-sample DataFrame. Must contain either ``label_normalized``
        or ``label``.
    vocab:
        The class vocabulary, typically the Nam vocabulary returned by
        :func:`build_nam_vocabulary`.

    Returns
    -------
    pandas.DataFrame
        A copy of ``df`` with a new ``int64`` column ``label_class_idx``.

    Raises
    ------
    ValueError
        If any row's ``label_normalized`` is not in ``vocab``. Callers
        should run :func:`filter_nam_and_chung_overlap` first to guarantee
        every retained row maps into the vocabulary.
    """
    if not vocab:
        raise ValueError("Cannot assign label_class_idx with an empty vocabulary")

    df = add_label_normalized(df)
    sorted_vocab = sorted(vocab)
    label_to_idx: dict[str, int] = {label: idx for idx, label in enumerate(sorted_vocab)}

    mapped = df["label_normalized"].map(label_to_idx)
    if mapped.isna().any():
        # Surface a small, deterministic preview of the offending labels
        # rather than the full list to keep error messages bounded.
        offenders = sorted(
            set(df.loc[mapped.isna(), "label_normalized"].astype(str).tolist())
        )
        preview = offenders[:5]
        raise ValueError(
            f"{len(offenders)} label(s) not present in vocabulary "
            f"(first {len(preview)}): {preview}"
        )

    out = df.copy()
    out["label_class_idx"] = mapped.astype("int64")
    return out


def assert_vocab_size(vocab: set[str], expected: int = EXPECTED_NAM_VOCAB_SIZE) -> None:
    """Raise :class:`ValueError` if ``len(vocab) != expected``.

    The default ``expected`` is :data:`EXPECTED_NAM_VOCAB_SIZE` (546). The
    parameter is kept open so unit tests can pin smaller synthetic
    vocabularies without monkey-patching the module constant.
    """
    actual = len(vocab)
    if actual != expected:
        raise ValueError(
            f"Vocabulary size mismatch: expected {expected}, got {actual}"
        )


# ---------------------------------------------------------------------------
# Missing-files report (task 2.6)
# ---------------------------------------------------------------------------
#
# Design contract (Component 1, step 5):
#
#     Resolve the source video path as ``Dataset/Video/Nam/{video_filename}``.
#     Mark ``exists_on_disk`` accordingly; emit a ``missing_files_report.csv``
#     for retained rows whose video is not present (Requirement 1.3). The
#     known Chung-overlap deficit (13 videos, e.g. ``W*.mp4``, ``D0156.mp4``)
#     lands here.
#
# Validates: Requirement 1.3.


#: Default root holding the curated Nam-dialect source videos. Frozen here
#: so callers (CLI driver, tests, notebooks) all agree on the same path
#: without re-deriving it. Asserted to lie under :data:`PROJECT_ROOT` at
#: import time via :func:`assert_under_root`.
DEFAULT_VIDEO_ROOT: Final[Path] = assert_under_root(
    PROJECT_ROOT / "Dataset" / "Video" / "Nam"
)


def resolve_video_paths(
    df: pd.DataFrame, video_root: Path | str = DEFAULT_VIDEO_ROOT
) -> pd.DataFrame:
    """Add ``video_path`` and ``exists_on_disk`` columns.

    For every row, build ``video_path = video_root / video_filename`` and
    set ``exists_on_disk`` to whether that file is present on disk. The
    returned DataFrame is a fresh copy; the input is not mutated.

    Parameters
    ----------
    df:
        Row-per-sample DataFrame; must expose a ``video_filename`` column,
        as produced by :func:`vsl.curation.label_xlsx_parser.parse_label_xlsx`
        followed by :func:`filter_nam_and_chung_overlap`.
    video_root:
        Directory holding the source videos. Defaults to
        :data:`DEFAULT_VIDEO_ROOT`. Asserted to lie under
        :data:`vsl.common.paths.PROJECT_ROOT` (Requirement 11.6).

    Returns
    -------
    pandas.DataFrame
        A copy of ``df`` with two new columns:

        * ``video_path`` (``str``) - the absolute filesystem path as a
          string. Stored as a string so the column round-trips through
          Parquet / CSV without surprises.
        * ``exists_on_disk`` (``bool``) - whether the file is present.

    Raises
    ------
    ValueError
        If ``video_filename`` is missing from ``df`` or if ``video_root``
        escapes the project root.
    """
    if "video_filename" not in df.columns:
        raise ValueError(
            "DataFrame missing required 'video_filename' column; "
            f"found columns: {list(df.columns)}"
        )

    resolved_root = assert_under_root(video_root)

    # Build paths with a single comprehension so iteration order matches
    # the input row order. ``Path.exists()`` is the cheapest presence
    # check on Windows for a few hundred files; on dataset scales >> 10^4
    # we would batch with ``os.scandir`` instead, but Phase 1 is bounded
    # to 560 retained rows.
    filenames = df["video_filename"].astype(str).tolist()
    paths = [resolved_root / fname for fname in filenames]
    exists = [p.is_file() for p in paths]

    out = df.copy()
    # Store the path as a string. ``str(Path)`` on Windows uses backslashes
    # which is the native form; downstream code can ``Path(...)`` it back.
    out["video_path"] = [str(p) for p in paths]
    out["exists_on_disk"] = exists

    n_present = int(sum(exists))
    n_missing = len(exists) - n_present
    _LOGGER.info(
        "Resolved %d video path(s) under %s: %d present, %d missing",
        len(exists),
        resolved_root,
        n_present,
        n_missing,
    )
    return out


def emit_missing_files_report(df: pd.DataFrame, output_csv_path: Path | str) -> Path:
    """Write a CSV listing rows with ``exists_on_disk == False``.

    Implements Requirement 1.3 / design Component 1 step 5: every retained
    row whose source video is absent from disk is recorded in a
    diagnostic CSV. The 13 known Chung-overlap deficits land in this
    report when run against the real dataset.

    The output directory is created on demand. A header is always written,
    even when there are zero missing rows, so a downstream consumer can
    rely on a stable schema.

    Parameters
    ----------
    df:
        DataFrame with ``exists_on_disk`` populated, typically the output
        of :func:`resolve_video_paths`.
    output_csv_path:
        Destination CSV path. Must lie under the project root
        (Requirement 11.6).

    Returns
    -------
    pathlib.Path
        The resolved absolute path to the written CSV.

    Raises
    ------
    ValueError
        If ``exists_on_disk`` is missing from ``df`` or the output path
        escapes the project root.
    """
    if "exists_on_disk" not in df.columns:
        raise ValueError(
            "DataFrame missing required 'exists_on_disk' column; "
            "call resolve_video_paths() first"
        )

    resolved_path = assert_under_root(output_csv_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    missing = df.loc[~df["exists_on_disk"].astype(bool)].copy()
    # Write with a stable column order: contract columns first, extras
    # appended in their original position. ``index=False`` because the
    # report is a diagnostic, not a primary key store.
    missing.to_csv(resolved_path, index=False, encoding="utf-8")

    _LOGGER.info(
        "Wrote missing-files report: %d row(s) -> %s",
        len(missing),
        resolved_path,
    )
    return resolved_path


def check_video_presence(
    df: pd.DataFrame, video_root: Path | str = DEFAULT_VIDEO_ROOT
) -> tuple[pd.DataFrame, int]:
    """Convenience wrapper: resolve paths and return ``(df, missing_count)``.

    Equivalent to::

        df_resolved = resolve_video_paths(df, video_root)
        missing_count = int((~df_resolved["exists_on_disk"]).sum())

    The CLI driver (task 2.10) and the test suite both want the resolved
    DataFrame plus a one-line count, so collapse that pattern here to
    avoid two-call duplication.
    """
    resolved = resolve_video_paths(df, video_root)
    missing_count = int((~resolved["exists_on_disk"].astype(bool)).sum())
    return resolved, missing_count


# ---------------------------------------------------------------------------
# Deduplication (task 2.8)
# ---------------------------------------------------------------------------


def deduplicate(
    df: pd.DataFrame, log_path: Path | str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop duplicate rows on ``(label_normalized, signer_id, video_filename)``.

    Implements Requirement 1.4 / design Component 1. The first occurrence
    (in input row order) of each duplicate group is kept as the canonical
    row; all later occurrences land in the returned removed-rows log. The
    two outputs partition the input row-by-row, so the conservation
    invariant

        len(deduped) + len(removed_log) == len(df)

    holds for every input.

    The deduplication key is :data:`DEDUP_KEY_COLUMNS`. ``label_normalized``
    is computed by :func:`add_label_normalized` when absent. ``video_filename``
    is required: this column is the per-sample identity in
    ``Dataset/label.xlsx`` (derived as ``D{id:04d}N.mp4`` by the parser) and
    has no defensible fallback. ``signer_id`` is **optional**: when the
    column is missing the function deduplicates on
    ``(label_normalized, video_filename)`` only, the same as treating every
    row as having an unknown but identical signer; the fallback is logged
    once at INFO level so that runs against the local-only spreadsheet
    (which does not carry a signer column) behave deterministically without
    surprising the caller.

    Parameters
    ----------
    df:
        Row-per-sample DataFrame. Must contain ``video_filename``, plus
        either ``label_normalized`` or ``label`` (the former is computed
        from the latter when missing).
    log_path:
        Optional path under the project root where the removed-rows log is
        written as CSV. If ``None``, no file is written; the caller can
        still inspect the second return value. The path must lie under
        :data:`vsl.common.paths.PROJECT_ROOT` (Requirement 11.6); a path
        that escapes the root raises :class:`ValueError` from
        :func:`vsl.common.paths.assert_under_root`. Parent directories are
        created if they do not already exist.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        ``(deduped_df, removed_log_df)``. ``deduped_df`` carries the
        canonical (first-occurrence) rows in input order with the index
        reset to ``0..N-1``. ``removed_log_df`` carries every duplicate
        row that was dropped, also with the index reset, with one
        additional column ``dedup_key`` summarising the matched key as a
        ``"|"``-joined string for human inspection.

    Raises
    ------
    ValueError
        If ``video_filename`` is missing, or if neither
        ``label_normalized`` nor ``label`` is present.
    """
    if "video_filename" not in df.columns:
        raise ValueError(
            "DataFrame missing required 'video_filename' column for "
            f"deduplication; found columns: {list(df.columns)}"
        )

    df = add_label_normalized(df)

    # Decide the effective key. ``signer_id`` is optional: when absent we
    # fall back to (label_normalized, video_filename), which is equivalent
    # to treating the dataset as single-signer. This matches the behaviour
    # of ``Dataset/label.xlsx`` which does not carry a signer column.
    if "signer_id" in df.columns:
        key_cols = list(DEDUP_KEY_COLUMNS)
    else:
        key_cols = ["label_normalized", "video_filename"]
        _LOGGER.info(
            "Deduplication: 'signer_id' column not present; falling back to "
            "key %s",
            tuple(key_cols),
        )

    # ``keep="first"`` flags every row *after* the first occurrence of a
    # given key as a duplicate. The boolean mask therefore identifies the
    # rows to drop, and its complement identifies the canonical rows.
    duplicate_mask = df.duplicated(subset=key_cols, keep="first")

    deduped = df.loc[~duplicate_mask].reset_index(drop=True).copy()
    removed = df.loc[duplicate_mask].reset_index(drop=True).copy()

    # Annotate the removed log with the matched key as a single string so
    # downstream consumers (CSV readers, spreadsheets) can group on a
    # single column without re-deriving the key.
    if len(removed) > 0:
        removed = removed.assign(
            dedup_key=removed[key_cols]
            .astype(str)
            .agg("|".join, axis=1)
        )
    else:
        # Preserve the column when the log is empty so the output schema
        # is stable across runs (downstream concatenation, etc.).
        removed = removed.assign(dedup_key=pd.Series(dtype="object"))

    _LOGGER.info(
        "Deduplication: %d row(s) retained, %d duplicate(s) removed "
        "(key=%s) from %d input row(s)",
        len(deduped),
        len(removed),
        tuple(key_cols),
        len(df),
    )

    if log_path is not None:
        resolved_log = assert_under_root(Path(log_path))
        resolved_log.parent.mkdir(parents=True, exist_ok=True)
        # ``utf-8-sig`` so Excel opens the Vietnamese labels without
        # mojibake; pandas defaults to plain UTF-8 which Excel mis-detects
        # as cp1252.
        removed.to_csv(resolved_log, index=False, encoding="utf-8-sig")
        _LOGGER.info("Wrote dedup log to %s (%d row(s))", resolved_log, len(removed))

    return deduped, removed


# ---------------------------------------------------------------------------
# Curated manifest emitter (task 2.9)
# ---------------------------------------------------------------------------
#
# Design contract (Component 1, step 8 + Data Models):
#
#     Emit ``data/manifests/nam_546_local.parquet`` with the schema in
#     §Data Models; embed ``manifest_hash`` (xxhash3_64) and
#     ``manifest_version``. If fewer than 546 classes have at least one
#     resolvable video, exit non-zero and write a per-class diagnostic
#     (Requirement 1.6).
#
# Validates: Requirements 1.5, 1.6.


#: Default value used to fill ``signer_id`` when the source spreadsheet does
#: not carry a signer column. The local ``Dataset/label.xlsx`` is recorded
#: by a single signer, so a constant placeholder is sufficient and matches
#: the design Data Models note ("``local_signer_0`` for the single local
#: signer (best effort)").
DEFAULT_SIGNER_ID: Final[str] = "local_signer_0"

#: Default value used to fill ``source_dataset`` for rows produced by the
#: local curation pipeline. External adapters set this to their own
#: identifier (``multi_vsl``, ``vsl400``, ...) when they emit their own
#: manifests later in Phase 2.
DEFAULT_SOURCE_DATASET: Final[str] = "local"

#: The full column ordering for ``data/manifests/nam_546_local.parquet`` per
#: design.md "Data Models" -> "Curated Local Manifest". ``manifest_hash`` is
#: appended last so it is the only column that needs to be computed *after*
#: the rest of the frame is finalised; ``compute_manifest_hash`` is invoked
#: on the frame with ``manifest_hash`` excluded so the hash is independent
#: of the column whose value it produces (otherwise the hash would depend
#: on itself).
MANIFEST_SCHEMA_COLUMNS: Final[tuple[str, ...]] = (
    "sample_id",
    "id",
    "label",
    "label_normalized",
    "label_class_idx",
    "region",
    "video_filename",
    "video_path",
    "signer_id",
    "source_dataset",
    "exists_on_disk",
    "has_special_chars",
    "manifest_version",
    "manifest_hash",
)


def assert_class_coverage(df: pd.DataFrame, vocab: set[str]) -> None:
    """Raise :class:`ValueError` if any class has no resolvable video.

    Implements Requirement 1.6 / design Component 1 step 9: every class in
    the target vocabulary must have *at least one* row in ``df`` whose
    source video resolves on disk (``exists_on_disk == True``). Classes
    that fail this check are listed in the error message so the caller can
    update the spreadsheet or the on-disk dataset before re-running.

    The function is intentionally a hard failure: the curated manifest is
    the canonical input to every downstream stage, and silently emitting a
    manifest where some classes have zero usable rows would corrupt
    extraction and training without any other diagnostic firing.

    Parameters
    ----------
    df:
        Curated DataFrame as produced by :func:`resolve_video_paths` (must
        have ``exists_on_disk``) and :func:`add_label_normalized` (must
        have ``label_normalized``).
    vocab:
        The target class vocabulary, typically the Nam vocabulary
        returned by :func:`build_nam_vocabulary`.

    Raises
    ------
    ValueError
        If at least one class in ``vocab`` has zero rows in ``df`` with
        ``exists_on_disk == True``. The error message lists every offending
        class name; for very large vocabularies a leading preview is shown
        with the full list following.
    """
    if "exists_on_disk" not in df.columns:
        raise ValueError(
            "DataFrame missing required 'exists_on_disk' column; "
            "call resolve_video_paths() before assert_class_coverage()"
        )
    if "label_normalized" not in df.columns:
        raise ValueError(
            "DataFrame missing required 'label_normalized' column; "
            "call add_label_normalized() before assert_class_coverage()"
        )

    # Classes with at least one resolvable video. ``astype(bool)`` defends
    # against pandas storing the column as object dtype after a CSV
    # round-trip that converts ``True``/``False`` to strings.
    resolvable = df.loc[df["exists_on_disk"].astype(bool)]
    classes_with_video = set(resolvable["label_normalized"].unique())
    missing_classes = sorted(vocab - classes_with_video)

    if missing_classes:
        preview = missing_classes[:10]
        n_missing = len(missing_classes)
        n_total = len(vocab)
        raise ValueError(
            f"{n_missing} of {n_total} class(es) have no resolvable video "
            f"(exists_on_disk=True). First {len(preview)}: {preview}. "
            f"Full list: {missing_classes}"
        )

    _LOGGER.info(
        "Class coverage check passed: %d/%d class(es) have at least one "
        "resolvable video",
        len(classes_with_video & vocab),
        len(vocab),
    )


def _build_manifest_frame(
    df: pd.DataFrame, *, manifest_version: str
) -> pd.DataFrame:
    """Build the curated manifest DataFrame in the canonical schema order.

    Adds columns required by the schema but absent from the curated input
    (``sample_id``, ``signer_id``, ``source_dataset``, ``has_special_chars``,
    ``manifest_version``), coerces dtypes, and reorders columns to
    :data:`MANIFEST_SCHEMA_COLUMNS` minus ``manifest_hash`` (which is
    computed and appended by the caller).

    The ``sample_id`` is derived as ``local__{video_filename_without_ext}``
    per the design Data Models note. ``video_filename`` is unique within the
    Nam-dialect on-disk dataset (each ``D{id:04d}N.mp4`` is distinct), so
    stripping the extension yields a stable per-row primary key. The
    ``local__`` prefix mirrors the per-source namespace used by the
    external-ingestion adapters in Phase 2 (``multi_vsl__...``,
    ``vsl400__...``) so the merged-manifest schema can append both halves
    without sample-id collisions.
    """
    out = df.copy()

    # ``label_normalized`` may already be present; ensure it is.
    out = add_label_normalized(out)

    # ``has_special_chars`` is computed from the raw ``label`` column per
    # design Component 1 (the flag aids the alias-table author when they
    # audit the ~32 labels with ``?``, ``/``, ``(``, ``)``).
    if "has_special_chars" not in out.columns:
        out["has_special_chars"] = out["label"].astype(str).map(has_special_chars)
    else:
        out["has_special_chars"] = out["has_special_chars"].astype(bool)

    # ``signer_id`` defaults to the single local signer when absent. When
    # present (e.g. an external adapter has provided a signer column) the
    # input value wins.
    if "signer_id" not in out.columns:
        out["signer_id"] = DEFAULT_SIGNER_ID
    else:
        # Fill blanks/NaN with the default; coerce to string for parquet.
        out["signer_id"] = (
            out["signer_id"].astype("string").fillna(DEFAULT_SIGNER_ID).astype(str)
        )

    # ``source_dataset`` defaults to ``"local"``. External adapters override.
    if "source_dataset" not in out.columns:
        out["source_dataset"] = DEFAULT_SOURCE_DATASET
    else:
        out["source_dataset"] = (
            out["source_dataset"]
            .astype("string")
            .fillna(DEFAULT_SOURCE_DATASET)
            .astype(str)
        )

    # ``sample_id`` = local__<filename without extension>. Path operations
    # avoid an extra regex compilation: ``Path(name).stem`` strips the
    # final extension only, which matches the ``D0001N`` / ``W0042``
    # naming conventions in ``Dataset/Video/Nam/``.
    out["sample_id"] = (
        "local__" + out["video_filename"].astype(str).map(lambda f: Path(f).stem)
    )

    # ``manifest_version`` is a free-form semver-ish string; store as object
    # so it survives Parquet without a categorical promotion.
    out["manifest_version"] = str(manifest_version)

    # Verify schema completeness *before* dtype coercion: a missing
    # required column should surface as a single descriptive ``ValueError``
    # rather than an opaque ``KeyError`` from a downstream ``.astype`` call.
    schema_minus_hash = [c for c in MANIFEST_SCHEMA_COLUMNS if c != "manifest_hash"]
    missing = [c for c in schema_minus_hash if c not in out.columns]
    if missing:
        raise ValueError(
            f"DataFrame missing required column(s) for curated manifest: "
            f"{missing}; have: {list(out.columns)}"
        )

    # Coerce a few key dtypes that downstream consumers depend on. ``id``
    # must be int64; ``label_class_idx`` int32 per design Data Models;
    # ``exists_on_disk`` bool; ``video_path`` string.
    out["id"] = out["id"].astype("int64")
    out["label_class_idx"] = out["label_class_idx"].astype("int32")
    out["exists_on_disk"] = out["exists_on_disk"].astype(bool)
    out["video_path"] = out["video_path"].astype(str)

    # Pick only the schema columns and drop everything else (e.g. helper
    # columns the caller may have added). ``manifest_hash`` is filled in
    # by :func:`emit_curated_manifest` after the frame is finalised.
    return out[schema_minus_hash].copy()


def emit_curated_manifest(
    df: pd.DataFrame,
    output_parquet_path: Path | str,
    *,
    manifest_version: str = "1.0",
) -> tuple[Path, str]:
    """Write the curated Parquet manifest with embedded ``manifest_hash``.

    Implements Requirement 1.5 / design Component 1 step 8 + Data Models.
    Writes the curated 546-class manifest to ``output_parquet_path`` with
    the schema declared in :data:`MANIFEST_SCHEMA_COLUMNS`. The
    ``manifest_hash`` is computed via
    :func:`vsl.common.manifests.compute_manifest_hash` over every other
    column (sorted by ``sample_id`` for determinism) and embedded as a
    column on every row; that means a downstream consumer can verify the
    hash without re-deriving the schema, and a hash mismatch surfaces as a
    loud per-row diagnostic rather than a silent file-level discrepancy.

    The hash is **independent of row order** in the input (sorted by
    ``sample_id`` before hashing) and **independent of the hash column
    itself** (excluded from the bytes that are hashed). So calling
    ``emit_curated_manifest`` twice on the same logical input produces the
    same hash, even if the second call reads back a Parquet file whose row
    order differs from the original.

    Parameters
    ----------
    df:
        Curated DataFrame. Must already contain at minimum:
        ``id``, ``label``, ``label_normalized`` (or ``label`` for
        derivation), ``region``, ``video_filename``, ``video_path``,
        ``exists_on_disk``, ``label_class_idx``. Optional columns
        (``signer_id``, ``source_dataset``, ``has_special_chars``) are
        derived with their defaults when missing.
    output_parquet_path:
        Destination Parquet path. Must lie under the project root
        (Requirement 11.6); the underlying
        :func:`vsl.common.manifests.write_parquet` enforces the guard.
    manifest_version:
        Manifest schema/version string embedded in every row. Defaults to
        ``"1.0"``. Bumping this string when the schema changes is what lets
        downstream stages refuse to load an incompatible manifest.

    Returns
    -------
    tuple[pathlib.Path, str]
        ``(written_path, manifest_hash)`` - the resolved Parquet path and
        the 16-character lowercase ``xxh3_64`` hex digest embedded in the
        ``manifest_hash`` column.

    Raises
    ------
    ValueError
        If a required input column is missing, or if
        ``output_parquet_path`` escapes the project root.
    """
    base = _build_manifest_frame(df, manifest_version=manifest_version)

    # Compute the hash over the canonical, hash-free frame. ``sample_id``
    # is the natural sort key: it is unique per row by construction (each
    # ``video_filename`` is distinct in the Nam-dialect dataset).
    manifest_hash = compute_manifest_hash(base, sort_by=["sample_id"])

    # Embed the hash as a column. Doing so on every row (rather than as
    # Parquet file metadata) is intentional: pandas/pyarrow round-trip the
    # column dtypes deterministically, but file-level metadata is brittle
    # across pyarrow versions. A per-row column round-trips cleanly and
    # makes ``df["manifest_hash"].nunique() == 1`` a one-line invariant
    # downstream consumers can assert.
    finalised = base.copy()
    finalised["manifest_hash"] = manifest_hash

    # Reorder once more to pin the canonical column order on disk.
    finalised = finalised[list(MANIFEST_SCHEMA_COLUMNS)]

    written_path = write_parquet(finalised, output_parquet_path)
    _LOGGER.info(
        "Wrote curated manifest: %d row(s), version=%s, hash=%s -> %s",
        len(finalised),
        manifest_version,
        manifest_hash,
        written_path,
    )
    return written_path, manifest_hash
