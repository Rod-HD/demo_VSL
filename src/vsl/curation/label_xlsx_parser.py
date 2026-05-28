"""Parser for ``Dataset/label.xlsx`` -> row-per-sample DataFrame.

This module implements task 2.3 (Phase 1 - Curation Pipeline) of
``tasks.md`` and the matching contract from ``design.md`` Component 1
"Curation Pipeline":

    Parse ``label.xlsx`` with ``pandas.read_excel`` into a row-per-sample
    DataFrame. The expected columns are ``id``, ``label``, ``region`` and
    a video filename (or a column from which it can be derived as
    ``D{id:04d}N.mp4``).

The actual on-disk schema observed in ``D:/Duy/LVCF/DACD/model/Dataset/label.xlsx``
is::

    ID        int64       1..4362
    VIDEO     object      e.g. "D0001N.mp4", "D0004.mp4"
    LABEL     object      e.g. "địa chỉ", "Miến Điện (nước Mi-an-ma)"
    REGION    object      one of {"Nam", "Bac", "Trung", "Chung"}

Note that the on-disk file uses uppercase column names and contains a fourth
region value ``"Trung"`` (Central dialect) which is not part of the
``{"Nam", "Chung", "Bac"}`` set the curation pipeline will keep. Per the
task description, encountering an unexpected region is a **warning**, not an
error: the downstream filter in ``vsl.curation.pipeline`` is responsible for
discarding non-target regions, so the parser must not lose those rows.

Public API:

* :func:`parse_label_xlsx` - read the spreadsheet and return a DataFrame
  with at minimum the columns ``id``, ``label``, ``region``,
  ``video_filename``. ``id`` is coerced to ``int64`` and the string columns
  to ``str`` (``object`` dtype) so downstream stages get a stable schema.

Validates: Requirement 1.1.
Design: Component 1 Curation Pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from vsl.common.paths import assert_under_root

__all__ = [
    "REQUIRED_COLUMNS",
    "KNOWN_REGIONS",
    "parse_label_xlsx",
    "derive_video_filename",
]

_LOGGER = logging.getLogger(__name__)


#: The column names the curation pipeline expects on the parser's output.
#: ``video_filename`` is derived when the spreadsheet does not provide it.
REQUIRED_COLUMNS: tuple[str, ...] = ("id", "label", "region", "video_filename")


#: Region values the downstream filter expects. Anything else (e.g.
#: ``"Trung"`` for the Central dialect) is logged as a warning but kept in
#: the DataFrame so the filter can decide what to do with it.
KNOWN_REGIONS: frozenset[str] = frozenset({"Nam", "Chung", "Bac"})


# Aliases that map raw spreadsheet column names (after lowercasing and
# stripping) to the canonical names the parser exposes. Anything in the
# spreadsheet that is not in this map is passed through unchanged so callers
# can pick up extra columns (e.g. signer ID) without a parser change.
_COLUMN_ALIASES: dict[str, str] = {
    "id": "id",
    "label": "label",
    "region": "region",
    "video": "video_filename",
    "video_filename": "video_filename",
    "filename": "video_filename",
}


def derive_video_filename(sample_id: int) -> str:
    """Return ``D{id:04d}N.mp4`` for a given integer sample id.

    The convention matches the on-disk Nam-dialect video naming under
    ``Dataset/Video/Nam/`` (e.g. ``D0001N.mp4``, ``D0042N.mp4``). The ``N``
    suffix encodes the Nam (Southern) dialect; this derivation is the
    fallback used by the curation pipeline when the spreadsheet does not
    carry an explicit filename column.
    """
    if not isinstance(sample_id, (int,)):
        # ``numpy.int64`` is not a Python ``int`` subclass on all platforms;
        # accept anything that can be coerced losslessly.
        sample_id = int(sample_id)
    if sample_id < 0:
        raise ValueError(f"sample_id must be non-negative, got {sample_id}")
    return f"D{sample_id:04d}N.mp4"


def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase / strip column names and apply :data:`_COLUMN_ALIASES`."""
    rename_map: dict[str, str] = {}
    for original in df.columns:
        key = str(original).strip().lower()
        canonical = _COLUMN_ALIASES.get(key, key)
        if canonical != original:
            rename_map[original] = canonical
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce ``id`` -> ``int64`` and string columns -> ``object`` of ``str``.

    ``pandas.read_excel`` returns ``int64`` for the ID column when the cells
    are all integers, but can fall back to ``float64`` if blanks slip in.
    Coercing here gives downstream stages a stable schema and a fast,
    explicit failure when an ID cannot be represented as an integer.
    """
    # ID: integer. ``Int64`` (nullable) -> raise if there are any nulls,
    # because the curation pipeline relies on a unique non-null ID per row.
    if df["id"].isna().any():
        n_missing = int(df["id"].isna().sum())
        raise ValueError(
            f"label.xlsx contains {n_missing} row(s) with missing ID; "
            "every row must carry an integer sample id"
        )
    # Round-trip through float -> int would silently corrupt large IDs, so
    # use ``astype('int64')`` which raises on non-integer floats.
    df["id"] = df["id"].astype("int64")

    # String columns. ``astype(str)`` would turn NaN into the literal "nan";
    # mask first to preserve the empty-string fallback for the
    # ``video_filename`` derivation step.
    for col in ("label", "region"):
        df[col] = df[col].astype("string").fillna("").astype(str)

    return df


def _resolve_video_filename(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a ``video_filename`` column exists, deriving it where missing.

    When the column is absent entirely, every row's filename is derived from
    ``id`` via :func:`derive_video_filename`. When the column is present but
    individual cells are blank or NaN, only those cells are derived; cells
    that already carry a non-empty filename are kept verbatim so that the
    spreadsheet remains the source of truth for known mappings.
    """
    if "video_filename" not in df.columns:
        df["video_filename"] = df["id"].map(derive_video_filename)
        return df

    # Coerce to string for uniform missing-value handling. NaN -> "" -> derive.
    series = df["video_filename"].astype("string").fillna("").astype(str).str.strip()
    missing_mask = series == ""
    if missing_mask.any():
        n_missing = int(missing_mask.sum())
        _LOGGER.info(
            "Deriving video_filename for %d row(s) with missing or blank entries",
            n_missing,
        )
        derived = df.loc[missing_mask, "id"].map(derive_video_filename)
        series = series.where(~missing_mask, derived)
    df["video_filename"] = series.astype(str)
    return df


def _warn_on_unknown_regions(df: pd.DataFrame) -> None:
    """Log a warning (not an error) for region values outside :data:`KNOWN_REGIONS`."""
    observed = set(df["region"].unique())
    unknown = observed - KNOWN_REGIONS
    # ``""`` (blank) is also surfaced as unknown so the curation step can
    # decide whether to drop or quarantine those rows.
    if unknown:
        # Sort for deterministic log output.
        _LOGGER.warning(
            "label.xlsx contains region value(s) outside %s: %s "
            "(rows kept; downstream filter will discard non-target regions)",
            sorted(KNOWN_REGIONS),
            sorted(unknown),
        )


def parse_label_xlsx(path: Path | str) -> pd.DataFrame:
    """Parse ``label.xlsx`` into a row-per-sample :class:`pandas.DataFrame`.

    The returned DataFrame is guaranteed to expose at minimum the columns
    listed in :data:`REQUIRED_COLUMNS` (``id``, ``label``, ``region``,
    ``video_filename``). ``id`` is ``int64``; ``label``, ``region``, and
    ``video_filename`` are ``object`` columns of plain ``str`` values.
    Any additional columns in the spreadsheet are passed through unchanged.

    Parameters
    ----------
    path:
        Path to the ``.xlsx`` file. The path is resolved and asserted to lie
        under the project root (Requirement 11.6); a path that escapes the
        root raises :class:`ValueError`.

    Returns
    -------
    pandas.DataFrame
        Row-per-sample table; one row per row of the spreadsheet, ordered
        as in the source file.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If a required column (``id``, ``label``, ``region``) is absent from
        the spreadsheet, if the path escapes the project root, or if the
        ``id`` column carries missing values.

    Notes
    -----
    Region values outside :data:`KNOWN_REGIONS` (e.g. ``"Trung"`` for the
    Central dialect) trigger a ``logging.WARNING`` but do **not** cause a
    failure. The downstream filter in :mod:`vsl.curation.pipeline` is
    responsible for discarding non-target regions per Requirement 1.2.
    """
    resolved = assert_under_root(path)
    if not resolved.exists():
        raise FileNotFoundError(f"label.xlsx not found at {resolved}")
    if not resolved.is_file():
        raise ValueError(f"label.xlsx path is not a regular file: {resolved}")

    _LOGGER.info("Reading label.xlsx from %s", resolved)
    df = pd.read_excel(resolved)
    _LOGGER.debug("Raw label.xlsx shape=%s columns=%s", df.shape, list(df.columns))

    df = _canonicalize_columns(df)

    missing_required = [c for c in ("id", "label", "region") if c not in df.columns]
    if missing_required:
        raise ValueError(
            f"label.xlsx is missing required column(s) {missing_required}; "
            f"found columns: {list(df.columns)}"
        )

    df = _coerce_dtypes(df)
    df = _resolve_video_filename(df)
    _warn_on_unknown_regions(df)

    # Reorder so the contract columns come first; preserve any extras as a
    # stable suffix so downstream callers can rely on integer position too.
    extras = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    df = df[list(REQUIRED_COLUMNS) + extras]

    _LOGGER.info(
        "Parsed label.xlsx: %d row(s), %d unique region(s), %d unique label(s)",
        len(df),
        df["region"].nunique(),
        df["label"].nunique(),
    )
    return df
