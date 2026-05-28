"""Property-based tests for cross-source duplicate dedup (task 3.8).

Implements **Property 4** from design.md / Correctness Properties:

    For any set of external-and-local manifest rows, the merged manifest
    shall contain exactly one canonical row per detected duplicate
    group, and the multiset union of the merged manifest and the dedup
    log shall equal the input multiset.

Validates: Requirement 2.4.
Design: Correctness Properties - Property 4, Component 2 External
Ingestion Pipeline - Cross-source dedup.

Sub-properties exercised
------------------------
The high-level "merged ∪ dedup_log == input as multisets" statement
decomposes into four machine-checkable invariants. The strategy assigns
every input row a unique ``external_id`` (UUID hex), so multiset
membership is captured by sets of ``external_id`` strings without losing
fidelity:

* **4a. Conservation** -- the disjoint union of the kept rows and the
  dedup log, taken as the set of ``external_id`` values, equals the
  input set. Equivalently: every input row appears in exactly one of the
  two outputs and no new rows are fabricated.
* **4b. One canonical per group** -- partition the input by the same
  rules :func:`cross_source_dedup` uses (exact bucket on
  ``(label_normalized, signer_id, mod_time_bucket)`` plus transitive
  fuzzy filename clustering at ``token_set_ratio >= 90``). For every
  cluster, exactly one member appears in the kept output and the rest
  appear in the dedup log.
* **4c. Idempotence** -- re-running dedup on the kept rows produces the
  same kept rows and an empty dedup log. The first pass must therefore
  remove every duplicate it can ever remove; a second pass cannot turn
  up new merges.
* **4d. Determinism** -- two independent calls on the same input
  produce identical output, including the row order of the kept list.

Notes on the relationship to task 3.7
-------------------------------------

This test imports :func:`vsl.ingestion.dedup.cross_source_dedup` directly
(the actual public symbol exported from ``src/vsl/ingestion/dedup.py``;
the task brief names the function ``dedup_cross_source`` but the
implementation lands in 3.7 as ``cross_source_dedup``, with the second
return value being the *removed-rows* dedup log rather than a "merged"
DataFrame). Property 4 holds either way: ``kept ∪ dedup_log`` is the
multiset that must equal the input.
"""

from __future__ import annotations

import uuid
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from rapidfuzz import fuzz

from vsl.ingestion.dedup import (
    DEFAULT_SIMILARITY_THRESHOLD,
    cross_source_dedup,
)


# ---------------------------------------------------------------------------
# Strategy: synthetic manifest rows
# ---------------------------------------------------------------------------

# Small label vocabulary so duplicate buckets actually form. The strings
# use ASCII-only "_" separators because the dedup step does not care
# about diacritics -- it operates on already-normalized labels.
_LABEL_POOL: tuple[str, ...] = (
    "xin_chao",
    "cam_on",
    "tam_biet",
    "yeu",
    "ghet",
)

_SIGNER_POOL: tuple[str, ...] = ("s1", "s2", "s3")

# Filenames are deliberately drawn from a near-collision pool so the
# fuzzy token_set_ratio comparator fires often enough to form clusters
# of size > 1. Each entry is paired with a precomputed ratio against
# every other entry below; we exploit that to mine genuine clusters in
# the verification half of the property test rather than re-running the
# fuzzy comparator under different normalisation rules.
_FILENAME_POOL: tuple[str, ...] = (
    "clip1.mp4",
    "clip2.mp4",
    "clip-1.MP4",
    "clip-2.MP4",
    "video_a.mp4",
    "video_b.mp4",
    "sample01.mp4",
    "sample02.mp4",
)

# 0-3 covers four distinct mod-time buckets when we pass
# ``mod_time_bucket_seconds=1`` to the dedup function. Using 1-second
# buckets lets us treat the integer bucket value as the row's
# ``mod_time`` directly and gives Hypothesis a finite, small bucket
# alphabet.
_BUCKET_POOL: tuple[int, ...] = (0, 1, 2, 3)


@st.composite
def manifest_row(draw: st.DrawFn) -> dict[str, Any]:
    """Generate one synthetic manifest row.

    The row carries every field :func:`cross_source_dedup` consumes:

    * ``external_id`` -- unique per row, drawn as a fresh ``uuid4().hex``
      so multiset comparison reduces to set comparison without losing
      fidelity. The dedup function only uses this field as a
      tie-breaker; uniqueness here is purely for the test's verifier.
    * ``label_normalized`` -- one of five canonical strings.
    * ``signer_id`` -- one of three signer ids.
    * ``mod_time`` -- the bucket index itself, paired with a 1-second
      bucket width below; this collapses ``floor(mod_time / 1) == bucket``
      so the four bucket values map to four buckets exactly.
    * ``video_path`` -- a basename drawn from
      :data:`_FILENAME_POOL`. The dedup function reads only the basename
      so we omit any directory prefix.
    """
    return {
        "external_id": uuid.uuid4().hex,
        "label_normalized": draw(st.sampled_from(_LABEL_POOL)),
        "signer_id": draw(st.sampled_from(_SIGNER_POOL)),
        "mod_time": draw(st.sampled_from(_BUCKET_POOL)),
        "video_path": draw(st.sampled_from(_FILENAME_POOL)),
        # Source dataset feeds the canonical-row priority. Mixing local
        # and external sources lets the test exercise the priority logic
        # implicitly via the "one canonical per group" property.
        "source_dataset": draw(
            st.sampled_from(("local", "multi_vsl", "vsl400", "voya_vsl", "qipedc"))
        ),
    }


def _manifest_rows() -> st.SearchStrategy[list[dict[str, Any]]]:
    """Generate a list of 0-20 synthetic manifest rows."""
    return st.lists(manifest_row(), min_size=0, max_size=20)


# ---------------------------------------------------------------------------
# Helpers: re-derive the dedup grouping for verification
# ---------------------------------------------------------------------------


def _expected_clusters(
    rows: list[dict[str, Any]],
    *,
    similarity_threshold: int = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[set[str]]:
    """Compute the expected duplicate clusters as sets of ``external_id``.

    Mirrors the two-stage matching contract from design Component 2:

    1. Exact bucket on ``(label_normalized, signer_id, mod_time)`` -- we
       use the raw ``mod_time`` here because the test passes
       ``mod_time_bucket_seconds=1``, which makes
       ``floor(mod_time / 1) == mod_time``.
    2. Transitive union-find on filename-basename token_set_ratio.

    Returns one set per cluster, including singleton clusters for rows
    that have no near-duplicates. The returned partition is a partition
    of the input ``external_id`` set.
    """
    by_bucket: dict[tuple[str, str, int], list[int]] = {}
    for idx, row in enumerate(rows):
        key = (row["label_normalized"], row["signer_id"], row["mod_time"])
        by_bucket.setdefault(key, []).append(idx)

    clusters: list[set[str]] = []
    for indices in by_bucket.values():
        # Per-bucket union-find on filename basenames.
        parent = list(range(len(indices)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                fi = rows[indices[i]]["video_path"]
                fj = rows[indices[j]]["video_path"]
                if fuzz.token_set_ratio(fi, fj) >= similarity_threshold:
                    union(i, j)

        groups: dict[int, set[str]] = {}
        for k, original_idx in enumerate(indices):
            groups.setdefault(find(k), set()).add(rows[original_idx]["external_id"])
        clusters.extend(groups.values())

    return clusters


def _ids(rows: list[dict[str, Any]]) -> set[str]:
    """Collect ``external_id`` values from a list of rows into a set."""
    return {r["external_id"] for r in rows}


# ---------------------------------------------------------------------------
# Property 4a: Conservation
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(rows=_manifest_rows())
def test_conservation_kept_disjoint_union_log_equals_input(
    rows: list[dict[str, Any]],
) -> None:
    """``kept_ids ⊎ dedup_log_ids == input_ids`` (disjoint union).

    The strategy issues a unique ``external_id`` per row, so multiset
    equality on the input collapses to set equality. The kept and log
    outputs must therefore (a) cover every input id exactly once and
    (b) never share an id between them.

    Validates: Requirement 2.4.
    """
    kept, log = cross_source_dedup(rows, mod_time_bucket_seconds=1)

    input_ids = _ids(rows)
    kept_ids = _ids(kept)
    log_ids = _ids(log)

    # No fabricated rows: every output id was in the input.
    assert kept_ids.issubset(input_ids), (
        f"kept rows contain ids not in input: {kept_ids - input_ids}"
    )
    assert log_ids.issubset(input_ids), (
        f"dedup log contains ids not in input: {log_ids - input_ids}"
    )
    # No row appears in both outputs.
    assert kept_ids.isdisjoint(log_ids), (
        f"id(s) appear in both kept and log: {kept_ids & log_ids}"
    )
    # Every input id appears in exactly one output.
    assert kept_ids | log_ids == input_ids, (
        f"missing ids in outputs: {input_ids - (kept_ids | log_ids)}"
    )
    # Length conservation falls out of the disjoint union but we assert
    # it directly so a counter-example points at the simpler invariant.
    assert len(kept) + len(log) == len(rows)


# ---------------------------------------------------------------------------
# Property 4b: One canonical per detected group
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(rows=_manifest_rows())
def test_exactly_one_canonical_per_cluster(
    rows: list[dict[str, Any]],
) -> None:
    """Every duplicate cluster contributes exactly one row to ``kept``.

    Re-derive the expected clustering from the same matching rules
    :func:`cross_source_dedup` declares (exact bucket on
    ``(label_normalized, signer_id, mod_time_bucket)`` plus transitive
    fuzzy filename union-find at ``token_set_ratio >= 90``) and assert
    that, for each cluster, exactly one ``external_id`` lands in
    ``kept`` and the remaining ``|cluster| - 1`` ids land in
    ``dedup_log``.

    Validates: Requirement 2.4.
    """
    kept, log = cross_source_dedup(rows, mod_time_bucket_seconds=1)
    kept_ids = _ids(kept)
    log_ids = _ids(log)

    clusters = _expected_clusters(rows)
    # Sanity: the cluster partition covers every input id exactly once.
    covered: set[str] = set()
    for cluster in clusters:
        assert cluster.isdisjoint(covered), (
            f"cluster overlap detected: {cluster & covered}"
        )
        covered |= cluster
    assert covered == _ids(rows)

    for cluster in clusters:
        in_kept = cluster & kept_ids
        in_log = cluster & log_ids
        assert len(in_kept) == 1, (
            f"cluster {cluster!r} produced {len(in_kept)} canonical rows; "
            f"expected exactly 1. kept_intersection={in_kept!r}, "
            f"log_intersection={in_log!r}"
        )
        assert len(in_log) == len(cluster) - 1, (
            f"cluster {cluster!r}: |log_intersection|={len(in_log)} "
            f"but |cluster|-1={len(cluster) - 1}"
        )


# ---------------------------------------------------------------------------
# Property 4c: Idempotence
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(rows=_manifest_rows())
def test_idempotent_on_canonical_rows(rows: list[dict[str, Any]]) -> None:
    """``dedup(kept) == (kept, [])``.

    Once the canonical rows are identified, a second pass must not find
    any further duplicates: every cluster has been collapsed to a single
    representative, so transitive matches are impossible. Equivalently,
    the kept output is a fixed point of the dedup operator.

    Validates: Requirement 2.4.
    """
    kept_first, _log_first = cross_source_dedup(rows, mod_time_bucket_seconds=1)
    kept_second, log_second = cross_source_dedup(kept_first, mod_time_bucket_seconds=1)

    assert log_second == [], (
        f"second-pass dedup produced a non-empty log: {log_second!r}"
    )
    # Equality on row dicts (and their order) is the strict statement of
    # the fixed-point property.
    assert kept_second == kept_first, (
        f"second-pass dedup changed the kept rows:\n"
        f"  first  = {kept_first!r}\n"
        f"  second = {kept_second!r}"
    )


# ---------------------------------------------------------------------------
# Property 4d: Determinism
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(rows=_manifest_rows())
def test_deterministic_across_repeated_calls(
    rows: list[dict[str, Any]],
) -> None:
    """Two calls with the same input produce identical outputs.

    Determinism is a precondition for reproducible manifests
    (Requirement 5.4 / 5.5 downstream). The dedup function does not
    accept a seed and must not depend on dict iteration order or
    similar implementation details. We compare both the kept rows and
    the dedup log row-for-row, including order.

    Validates: Requirement 2.4 (and the determinism precondition shared
    with Requirement 5.4).
    """
    a_kept, a_log = cross_source_dedup(rows, mod_time_bucket_seconds=1)
    b_kept, b_log = cross_source_dedup(rows, mod_time_bucket_seconds=1)

    assert a_kept == b_kept, (
        f"non-deterministic kept rows:\n  call_a={a_kept!r}\n  call_b={b_kept!r}"
    )
    # ``dedup_reason`` is a free-form string that includes a formatted
    # ratio; comparing the dicts directly catches drift in either the
    # row payload or the log message.
    assert a_log == b_log, (
        f"non-deterministic dedup log:\n  call_a={a_log!r}\n  call_b={b_log!r}"
    )
