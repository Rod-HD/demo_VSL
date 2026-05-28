"""Cross-source duplicate detection for the external ingestion pipeline.

Implements task 3.7 (Phase 2 - External Dataset Integration):

    Group on (label_normalized, signer_id, filename_basename,
    mod_time_bucket) with RapidFuzz token-set ratio >= 90; keep one
    canonical row, log the rest.

The duplicate-group definition matches design.md Component 2 - "Cross-source
dedup":

    A duplicate group is ``(label_normalized, signer_id, filename_basename,
    mod_time_bucket)`` with a fuzzy filename comparator (RapidFuzz
    token-set ratio >= 90). One canonical row per group is retained
    (Requirement 2.4).

Concretely the matching is performed in two stages:

1. **Exact bucketing** on ``(label_normalized, signer_id, mod_time_bucket)``
   where ``mod_time_bucket = floor(mod_time / mod_time_bucket_seconds)``.
   Rows whose modification timestamps fall in different buckets are never
   merged even if every other field agrees.
2. **Fuzzy clustering** within each bucket: two rows are linked when the
   RapidFuzz ``token_set_ratio`` of their video/keypoint filename basenames
   meets ``similarity_threshold`` (default 90). Links are transitive
   (union-find), so a cluster can contain more than two rows.

Canonical row selection uses the source-priority order

    local > multi_vsl > vsl400 > voya_vsl > qipedc

with a deterministic ``external_id`` lexicographic tie-break, so the same
input set produces the same canonical row regardless of the order in which
rows are passed in.

Validates: Requirement 2.4.
Design: Component 2 External Ingestion Pipeline - Cross-source dedup.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

__all__ = [
    "DEFAULT_MOD_TIME_BUCKET_SECONDS",
    "DEFAULT_SIMILARITY_THRESHOLD",
    "DEDUP_LOG_COLUMNS",
    "SOURCE_PRIORITY_DATAFRAME",
    "SOURCE_PRIORITY",
    "cross_source_dedup",
    "dedup_cross_source",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


#: Default RapidFuzz ``token_set_ratio`` threshold above which two filenames
#: in the same exact bucket are treated as duplicates. Mirrors the design
#: contract ("RapidFuzz token-set ratio >= 90").
DEFAULT_SIMILARITY_THRESHOLD: int = 90

#: Default modification-time bucket width in seconds. One hour was chosen so
#: that re-encodings of the same clip on the same day still bucket together
#: while genuine recordings made hours apart fall in different buckets.
DEFAULT_MOD_TIME_BUCKET_SECONDS: int = 3600

#: Source-priority order. Lower index = higher priority. The first source
#: present in a duplicate cluster wins canonical row selection. The order
#: reflects design intent: prefer the locally-curated 546-class manifest,
#: then the high-quality external corpora in design Component 2's table
#: (Multi-VSL, VSL400, VOYA_VSL, QIPEDC).
SOURCE_PRIORITY: tuple[str, ...] = (
    "local",
    "multi_vsl",
    "vsl400",
    "voya_vsl",
    "qipedc",
)

#: Priority assigned to rows whose ``source_dataset`` is missing or
#: unrecognised. Pushed past every known source so an unknown row never
#: outranks a known one.
_FALLBACK_PRIORITY: int = len(SOURCE_PRIORITY)

#: Per-row fields that must be present in every input dict.
_REQUIRED_KEYS: tuple[str, ...] = ("label_normalized", "signer_id", "mod_time")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _row_basename(row: dict[str, Any], idx: int) -> str:
    """Return the filename basename for ``row``, preferring ``video_path``.

    Falls back to ``keypoint_path`` so VOYA_VSL-style keypoint-only samples
    can participate in the same dedup pass as video samples (Requirement
    2.6).
    """
    video_path = row.get("video_path")
    keypoint_path = row.get("keypoint_path")
    if video_path:
        return os.path.basename(str(video_path))
    if keypoint_path:
        return os.path.basename(str(keypoint_path))
    raise ValueError(
        f"row {idx} must have a non-empty 'video_path' or 'keypoint_path'"
    )


def _row_priority(row: dict[str, Any]) -> int:
    """Return the source-priority index for ``row``.

    Unknown or missing ``source_dataset`` values fall back to a priority
    past every known source so they never outrank a known source.
    """
    src = row.get("source_dataset")
    if src is None:
        return _FALLBACK_PRIORITY
    try:
        return SOURCE_PRIORITY.index(str(src))
    except ValueError:
        return _FALLBACK_PRIORITY


def _row_external_id(row: dict[str, Any]) -> str:
    """Return the row's ``external_id`` as a string, defaulting to ``""``."""
    raw = row.get("external_id")
    return "" if raw is None else str(raw)


def _validate_row(row: dict[str, Any], idx: int) -> None:
    """Raise ``ValueError`` if ``row`` is missing a required field."""
    if not isinstance(row, dict):
        raise TypeError(f"row {idx} must be a dict, got {type(row).__name__}")
    for key in _REQUIRED_KEYS:
        if key not in row:
            raise ValueError(f"row {idx} missing required field: {key!r}")


def _bucket_index(mod_time: Any, idx: int, bucket_seconds: int) -> int:
    """Compute the integer bucket index for a POSIX ``mod_time``.

    ``mod_time`` may arrive as ``int``, ``float``, or numeric ``str``;
    coerce defensively and surface a clear error on garbage input so the
    pipeline diagnostics point at the bad row.
    """
    try:
        as_float = float(mod_time)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"row {idx} has non-numeric 'mod_time': {mod_time!r}"
        ) from exc
    return int(as_float // bucket_seconds)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def cross_source_dedup(
    rows: list[dict[str, Any]],
    *,
    similarity_threshold: int = DEFAULT_SIMILARITY_THRESHOLD,
    mod_time_bucket_seconds: int = DEFAULT_MOD_TIME_BUCKET_SECONDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate ``rows`` across sources using RapidFuzz filename matching.

    Each input row must carry at least:

    * ``label_normalized`` (str) - NFC + ASCII-lowercase canonical label.
    * ``signer_id`` (str) - signer identifier from the source dataset.
    * ``mod_time`` (numeric) - POSIX timestamp of the source media file.
    * ``video_path`` *or* ``keypoint_path`` - one must be a non-empty path.
      The basename of whichever is present feeds the fuzzy comparator.

    Optional fields used for canonical-row selection:

    * ``source_dataset`` - one of the values in :data:`SOURCE_PRIORITY`.
      Rows from unknown sources are deprioritised.
    * ``external_id`` - lexicographic tie-breaker among rows of the same
      priority; ensures determinism even when two rows are otherwise
      indistinguishable.

    Args:
        rows: Manifest rows to deduplicate. Not mutated.
        similarity_threshold: Minimum ``token_set_ratio`` (0-100) for two
            filenames in the same exact bucket to be merged. Defaults to
            90 per design Component 2.
        mod_time_bucket_seconds: Width of the modification-time bucket. A
            ``mod_time`` difference larger than this between two otherwise
            matching rows prevents merging.

    Returns:
        ``(kept_rows, dedup_log_rows)`` where each list preserves the
        original input order. ``kept_rows`` contains exactly one canonical
        row per detected duplicate cluster, plus every non-duplicated row.
        ``dedup_log_rows`` contains a copy of every removed row with an
        added ``dedup_reason`` string identifying the canonical row it
        merged into and the ``token_set_ratio`` that triggered the merge.

    Raises:
        ValueError: When a row is missing a required field, has a
            non-numeric ``mod_time``, has neither ``video_path`` nor
            ``keypoint_path``, or when ``mod_time_bucket_seconds`` is not
            strictly positive.
    """
    if mod_time_bucket_seconds <= 0:
        raise ValueError(
            f"mod_time_bucket_seconds must be > 0, got {mod_time_bucket_seconds}"
        )

    if not rows:
        return [], []

    # Validate up front so we never produce a partial result on bad input.
    indexed: list[tuple[int, dict[str, Any], str, int]] = []
    for idx, row in enumerate(rows):
        _validate_row(row, idx)
        basename = _row_basename(row, idx)
        bucket = _bucket_index(row["mod_time"], idx, mod_time_bucket_seconds)
        indexed.append((idx, row, basename, bucket))

    # Stage 1: exact bucketing on (label_normalized, signer_id, bucket).
    buckets: dict[tuple[str, str, int], list[tuple[int, dict[str, Any], str]]] = {}
    for idx, row, basename, bucket in indexed:
        key = (str(row["label_normalized"]), str(row["signer_id"]), bucket)
        buckets.setdefault(key, []).append((idx, row, basename))

    kept: list[tuple[int, dict[str, Any]]] = []
    dedup_log: list[tuple[int, dict[str, Any]]] = []

    # Iterate buckets in a deterministic order so the rare case where two
    # rows in different buckets share an ``external_id`` still produces a
    # stable trace in logs.
    for bucket_key in sorted(buckets.keys()):
        members = buckets[bucket_key]
        if len(members) == 1:
            kept.append((members[0][0], members[0][1]))
            continue

        # Stage 2: fuzzy cluster within the bucket. Sort by (external_id,
        # original index) so cluster construction is independent of input
        # row order. The original index is appended as a stable
        # tie-breaker for rows that share an ``external_id`` (which would
        # be a bug upstream, but we still want determinism in that case).
        sorted_members = sorted(
            members,
            key=lambda m: (_row_external_id(m[1]), m[0]),
        )

        clusters = _cluster_by_filename(sorted_members, similarity_threshold)

        for cluster in clusters:
            if len(cluster) == 1:
                kept.append((cluster[0][0], cluster[0][1]))
                continue

            canonical = _select_canonical(cluster)
            kept.append((canonical[0], canonical[1]))

            canon_basename = canonical[2]
            canon_external_id = _row_external_id(canonical[1])
            for member in cluster:
                if member[0] == canonical[0]:
                    continue
                ratio = fuzz.token_set_ratio(member[2], canon_basename)
                logged = dict(member[1])
                logged["dedup_reason"] = (
                    f"merged into canonical external_id={canon_external_id!r} "
                    f"(token_set_ratio={ratio:.2f})"
                )
                dedup_log.append((member[0], logged))

    # Restore input order on both outputs so downstream consumers see a
    # stable, predictable layout.
    kept.sort(key=lambda x: x[0])
    dedup_log.sort(key=lambda x: x[0])

    return [r for _, r in kept], [r for _, r in dedup_log]


# ---------------------------------------------------------------------------
# Clustering primitives
# ---------------------------------------------------------------------------


def _cluster_by_filename(
    members: list[tuple[int, dict[str, Any], str]],
    similarity_threshold: int,
) -> list[list[tuple[int, dict[str, Any], str]]]:
    """Group ``members`` into transitive clusters by RapidFuzz filename ratio.

    Uses a small union-find. Pairwise comparison is O(N^2) within the
    bucket; buckets are tightly constrained by exact label + signer +
    mod-time-bucket so N is expected to be small (typically 1-5).
    """
    n = len(members)
    parent = list(range(n))

    def find(x: int) -> int:
        # Iterative path compression keeps the call non-recursive in case a
        # bucket is unusually large.
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # Always attach the larger root to the smaller so the cluster
        # representative is deterministic regardless of which row arrived
        # first in the union pass.
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            ratio = fuzz.token_set_ratio(members[i][2], members[j][2])
            if ratio >= similarity_threshold:
                union(i, j)

    clusters: dict[int, list[tuple[int, dict[str, Any], str]]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(members[i])

    # Sort clusters by their first member's external_id for a stable
    # iteration order in callers (e.g. log emission).
    return sorted(
        clusters.values(),
        key=lambda c: (_row_external_id(c[0][1]), c[0][0]),
    )


def _select_canonical(
    cluster: list[tuple[int, dict[str, Any], str]],
) -> tuple[int, dict[str, Any], str]:
    """Pick the canonical row from a cluster.

    Selection order:

    1. Highest priority source (lowest :data:`SOURCE_PRIORITY` index).
    2. Lexicographically smallest ``external_id``.
    3. Smallest original input index.

    The third tie-break is purely defensive; the first two are sufficient
    in the manifest schemas this module operates on.
    """
    return min(
        cluster,
        key=lambda m: (_row_priority(m[1]), _row_external_id(m[1]), m[0]),
    )
