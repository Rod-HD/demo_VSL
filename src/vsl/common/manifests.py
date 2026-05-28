"""Parquet manifest I/O and content-hashing.

Implements the contract from `tasks.md` Phase 0 task 1.7 and `design.md`
"Cross-cutting Concerns" + "Data Models":

    `read_parquet(path) -> pd.DataFrame`
    `write_parquet(df, path)`
    `compute_manifest_hash(df, sort_by) -> str`
        xxhash3_64 over the stably-sorted DataFrame's canonical bytes.

The hash is the manifest's identity for downstream pipelines (split
manifests carry an ``input_manifest_hash`` so re-running with the same
inputs produces the same splits, per Property 11 / Requirement 5.5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import xxhash

from .paths import assert_under_root


def read_parquet(path: Path | str) -> pd.DataFrame:
    """Load a Parquet manifest into a ``pandas.DataFrame``.

    The path is asserted to live under the project root before reading
    (Requirement 11.6) - manifests are project artifacts and should never
    be read from arbitrary locations on disk.
    """
    resolved = assert_under_root(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Manifest not found: {resolved}")
    return pd.read_parquet(resolved)


def write_parquet(df: pd.DataFrame, path: Path | str) -> Path:
    """Write a DataFrame as Parquet under the project root.

    Parent directories are created on demand; the path is asserted to live
    under the project root (Requirement 11.6). Returns the resolved path so
    callers can log it directly.
    """
    resolved = assert_under_root(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(resolved, index=False)
    return resolved


def compute_manifest_hash(
    df: pd.DataFrame,
    sort_by: Iterable[str] | None = None,
) -> str:
    """Return ``xxh3_64`` hex digest of the stably-sorted DataFrame bytes.

    Parameters
    ----------
    df:
        Manifest to hash. Sorted by ``sort_by`` before hashing so row order
        in the source file does not change the hash.
    sort_by:
        Column names to sort by. If ``None``, the entire DataFrame is sorted
        by all of its columns in their declared order. ``mergesort`` is used
        for the sort step because it is stable.

    Returns
    -------
    str
        16-character lowercase hex digest of the sorted DataFrame's
        canonical CSV bytes. CSV is used (rather than Parquet) because two
        Parquet files containing identical logical data can differ at the
        byte level (block boundaries, compression, write metadata) which
        would defeat the "stable hash" contract.
    """
    if sort_by is None:
        sort_columns: list[str] = list(df.columns)
    else:
        sort_columns = list(sort_by)
        missing = [c for c in sort_columns if c not in df.columns]
        if missing:
            raise KeyError(f"sort_by columns missing from DataFrame: {missing}")

    if sort_columns:
        sorted_df = df.sort_values(
            by=sort_columns,
            kind="mergesort",  # stable; required for deterministic hashing
            ignore_index=True,
        )
    else:
        sorted_df = df.reset_index(drop=True)

    # Canonical byte form: UTF-8 CSV without index, with a fixed column order
    # taken from the (sorted) DataFrame. Floats use a stable repr so the
    # hash is robust across pandas versions that tweak default formatting.
    canonical = sorted_df.to_csv(
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    ).encode("utf-8")

    return xxhash.xxh3_64(canonical).hexdigest()


__all__ = ["read_parquet", "write_parquet", "compute_manifest_hash"]
