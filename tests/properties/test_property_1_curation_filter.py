"""Property-based tests for the curation filter (task 2.5).

Implements **Property 1** from design.md / Correctness Properties:

    For any input ``label.xlsx``-style table, the curated manifest shall
    contain exactly those rows whose ``region == "Nam"`` or whose
    ``region == "Chung"`` and ``label_normalized`` is in the Nam vocabulary,
    the curated manifest shall have unique
    ``(label_normalized, signer_id, video_filename)`` keys, and the union
    of the curated manifest and the deduplication log shall equal the
    post-filter input table.

Validates: Requirements 1.1, 1.2, 1.4, 1.5, 2.3.
Design: Correctness Properties - Property 1.

Scope note (forward-looking conservation half).
------------------------------------------------
The deduplication step lives in task 2.8 (``vsl.curation.pipeline`` is
extended later with ``deduplicate_with_log``). The "``curated ∪ dedup_log
== post_filter_input``" half of Property 1 therefore cannot be exercised
end-to-end yet. We pin the parts of the property that the *current*
implementation supports:

* **Filter membership** - every retained row satisfies the
  Nam-or-Chung-overlap predicate; every dropped row violates it.
* **Vocab determinism** - ``build_nam_vocabulary`` equals the
  mathematical set ``{normalize(label) | region == "Nam"}``.
* **Class-index range** - ``assign_label_class_idx`` outputs lie in
  ``[0, len(vocab))`` and are deterministic across input row orderings.
* **Pre-dedup uniqueness contract** - on the *post-filter* table where
  ``(label_normalized, signer_id, video_filename)`` is already unique by
  construction, the filter never fabricates collisions. The full
  uniqueness-after-deduplication assertion is added in task 3.8 / 2.8.

The conservation set-equality property is exercised in task 2.8's
property test once :func:`deduplicate_with_log` exists; it is documented
here as a TODO for traceability.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
import pandas as pd

from vsl.curation.normalize import normalize_label
from vsl.curation.pipeline import (
    CHUNG_REGION,
    NAM_REGION,
    add_label_normalized,
    assign_label_class_idx,
    build_nam_vocabulary,
    filter_nam_and_chung_overlap,
)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Small, bounded alphabets keep generated tables understandable in
# counter-examples and ensure Hypothesis can discover overlap between Nam
# and Chung labels with reasonable density (the interesting case for the
# filter contract). Labels are deliberately drawn from a *finite* pool so
# Chung-overlap collisions occur often enough to exercise the
# membership predicate in both directions.
_LABEL_POOL: tuple[str, ...] = (
    "xin chào",
    "cảm ơn",
    "tạm biệt",
    "địa chỉ",
    "không thuộc",
    "Xin Chào",  # case + whitespace variants exercise the normalizer
    "  cảm   ơn  ",
    "TẠM BIỆT",
    "đất nước",
    "ngày mai",
)

_REGION_POOL: tuple[str, ...] = (NAM_REGION, CHUNG_REGION, "Bac", "Trung")


@st.composite
def synthetic_table(draw: st.DrawFn) -> pd.DataFrame:
    """Generate a small ``label.xlsx``-style DataFrame.

    The strategy emits 0-30 rows over a finite label pool of 10 strings
    and the four region tags Nam / Chung / Bac / Trung. ``id`` is unique
    and monotonically increasing within an example so ``video_filename``
    (derived as ``D{id:04d}N.mp4``) is unique per row, which is the
    pre-dedup contract the filter operates against. ``signer_id`` is
    drawn from a small pool so that collisions on the
    ``(label_normalized, signer_id, video_filename)`` key are *possible*
    in principle but will not occur in this strategy because
    ``video_filename`` is a per-row primary key.
    """
    n = draw(st.integers(min_value=0, max_value=30))
    rows: list[dict] = []
    for i in range(n):
        rows.append(
            {
                "id": i + 1,
                "label": draw(st.sampled_from(_LABEL_POOL)),
                "region": draw(st.sampled_from(_REGION_POOL)),
                "video_filename": f"D{i + 1:04d}N.mp4",
                "signer_id": draw(
                    st.sampled_from(("S001", "S002", "S003", "S004"))
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["id", "label", "region", "video_filename", "signer_id"],
    )


# ---------------------------------------------------------------------------
# Property 1a: Filter membership equality
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_filter_membership_retained_rows_satisfy_predicate(df: pd.DataFrame) -> None:
    """Every retained row is Nam, or Chung-overlap with the Nam vocabulary.

    This is the forward direction of the filter membership equality from
    Property 1: ``filter_nam_and_chung_overlap(df, vocab)`` must return a
    subset of ``df`` whose every row satisfies the predicate
    ``region == "Nam" OR (region == "Chung" AND label_normalized in vocab)``.

    Validates: Requirements 1.1, 1.2.
    """
    vocab = build_nam_vocabulary(df)
    out = filter_nam_and_chung_overlap(df, vocab)

    for _, row in out.iterrows():
        region = row["region"]
        label_norm = row["label_normalized"]
        assert region == NAM_REGION or (
            region == CHUNG_REGION and label_norm in vocab
        ), (
            f"retained row violates filter predicate: "
            f"region={region!r} label_normalized={label_norm!r} "
            f"vocab_contains={label_norm in vocab}"
        )


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_filter_membership_dropped_rows_violate_predicate(df: pd.DataFrame) -> None:
    """Every dropped row violates the Nam-or-Chung-overlap predicate.

    The reverse direction of the filter membership equality from
    Property 1: each row in ``df`` that does not appear in the filtered
    output must fail the predicate. Combined with the forward direction
    above, the two together pin set-equality of the filter operation.

    Validates: Requirements 1.1, 1.2, 2.3.
    """
    df_with_norm = add_label_normalized(df)
    vocab = build_nam_vocabulary(df)
    out = filter_nam_and_chung_overlap(df, vocab)

    retained_ids = set(out["id"].tolist())
    dropped = df_with_norm.loc[~df_with_norm["id"].isin(retained_ids)]

    for _, row in dropped.iterrows():
        region = row["region"]
        label_norm = row["label_normalized"]
        # The predicate must be False for every dropped row.
        assert not (
            region == NAM_REGION
            or (region == CHUNG_REGION and label_norm in vocab)
        ), (
            f"dropped row should have been retained: "
            f"region={region!r} label_normalized={label_norm!r}"
        )


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_filter_is_a_partition_of_input(df: pd.DataFrame) -> None:
    """Retained ∪ dropped == input, as multisets of ``id``.

    A filter must neither lose nor fabricate rows. Together with the two
    membership directions above, this is the structural shape of the
    set-equality conservation property: the filtered table partitions
    the input by the predicate. The full ``curated ∪ dedup_log == input``
    statement is forward-looking (see module docstring); this assertion
    is its post-filter, pre-dedup version.

    Validates: Requirements 1.1, 1.2.
    """
    vocab = build_nam_vocabulary(df)
    out = filter_nam_and_chung_overlap(df, vocab)

    retained_ids = sorted(out["id"].tolist())
    input_ids = sorted(df["id"].tolist())

    # Retained is a sub-multiset of input.
    assert set(retained_ids).issubset(set(input_ids))
    # Filter never duplicates a row.
    assert len(retained_ids) == len(set(retained_ids))
    # Output count + dropped count == input count.
    n_dropped = len(input_ids) - len(retained_ids)
    assert n_dropped >= 0


# ---------------------------------------------------------------------------
# Property 1b: Vocabulary determinism
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_nam_vocabulary_equals_normalized_nam_labels(df: pd.DataFrame) -> None:
    """``build_nam_vocabulary(df) == {normalize(label) | region == "Nam"}``.

    The vocabulary builder must be a pure function of the Nam-region
    rows of the input table. This pins both the mathematical definition
    and the use of the canonical normalizer (no hidden alias mapping).

    Validates: Requirements 1.1, 1.5.
    """
    vocab = build_nam_vocabulary(df)
    expected = {
        normalize_label(label)
        for label, region in zip(df["label"], df["region"])
        if region == NAM_REGION
    }
    assert vocab == expected


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_nam_vocabulary_invariant_under_row_permutation(df: pd.DataFrame) -> None:
    """The vocabulary is the same regardless of input row order.

    Sets are unordered by construction, so this is a sanity check that
    the implementation does not accidentally depend on row position
    (e.g. via an ``iloc[0]``-style early-exit). Determinism across
    permutations is a precondition for downstream reproducibility.

    Validates: Requirement 1.5.
    """
    vocab_original = build_nam_vocabulary(df)
    shuffled = df.sample(frac=1, random_state=0).reset_index(drop=True)
    vocab_shuffled = build_nam_vocabulary(shuffled)
    assert vocab_original == vocab_shuffled


# ---------------------------------------------------------------------------
# Property 1c: Class index range and determinism
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_class_index_in_valid_range(df: pd.DataFrame) -> None:
    """Every assigned ``label_class_idx`` lies in ``[0, len(vocab))``.

    This is the bounded-range half of the class-index contract from
    Requirement 1.5. We exercise it on the post-filter table because
    ``assign_label_class_idx`` requires every row's ``label_normalized``
    to be in the vocabulary; rows not in the vocabulary are dropped
    upstream by ``filter_nam_and_chung_overlap``.

    Validates: Requirement 1.5.
    """
    vocab = build_nam_vocabulary(df)
    filtered = filter_nam_and_chung_overlap(df, vocab)

    if len(filtered) == 0 or len(vocab) == 0:
        # ``assign_label_class_idx`` requires a non-empty vocabulary;
        # the trivial zero-row case has nothing to assert on.
        return

    indexed = assign_label_class_idx(filtered, vocab)
    n_classes = len(vocab)
    assert indexed["label_class_idx"].min() >= 0
    assert indexed["label_class_idx"].max() < n_classes
    assert indexed["label_class_idx"].dtype == "int64"


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_class_index_deterministic_across_row_orderings(df: pd.DataFrame) -> None:
    """Same ``label_normalized`` always maps to the same class index.

    The contract is "sort the vocabulary lexicographically, then assign
    indices by position". This is a property of the vocabulary itself,
    not of the input row order, so two permutations of the same input
    must yield identical (label_normalized -> label_class_idx) maps.

    Validates: Requirements 1.5, 5.4.
    """
    vocab = build_nam_vocabulary(df)
    filtered = filter_nam_and_chung_overlap(df, vocab)
    if len(filtered) == 0 or len(vocab) == 0:
        return

    indexed_original = assign_label_class_idx(filtered, vocab)
    indexed_shuffled = assign_label_class_idx(
        filtered.sample(frac=1, random_state=42).reset_index(drop=True), vocab
    )

    map_original = dict(
        zip(indexed_original["label_normalized"], indexed_original["label_class_idx"])
    )
    map_shuffled = dict(
        zip(indexed_shuffled["label_normalized"], indexed_shuffled["label_class_idx"])
    )
    assert map_original == map_shuffled


# ---------------------------------------------------------------------------
# Property 1d: Pre-dedup uniqueness contract
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(df=synthetic_table())
def test_filter_does_not_introduce_duplicate_keys(df: pd.DataFrame) -> None:
    """The filter preserves uniqueness of the dedup key.

    Property 1's "unique ``(label_normalized, signer_id, video_filename)``
    keys" clause is enforced jointly by the filter (it must not fabricate
    collisions) and the deduplication step in task 2.8 (it must collapse
    any pre-existing collisions). The strategy guarantees the input has
    unique ``video_filename`` per row, so the post-filter table must have
    unique composite keys as well; full collision-collapsing is exercised
    by task 2.8's property test once dedup is implemented.

    Validates: Requirements 1.4, 1.5.
    """
    vocab = build_nam_vocabulary(df)
    out = filter_nam_and_chung_overlap(df, vocab)
    if len(out) == 0:
        return

    keys = list(zip(out["label_normalized"], out["signer_id"], out["video_filename"]))
    assert len(keys) == len(set(keys)), (
        f"filter produced duplicate composite keys: "
        f"{len(keys)} rows but {len(set(keys))} unique keys"
    )
