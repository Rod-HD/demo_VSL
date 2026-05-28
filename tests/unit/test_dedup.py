"""Deterministic unit tests for :func:`vsl.ingestion.dedup.cross_source_dedup`.

Pinned cases for task 3.7 (Phase 2 - External Dataset Integration):

    Group on ``(label_normalized, signer_id, filename_basename,
    mod_time_bucket)`` with RapidFuzz token-set ratio >= 90; keep one
    canonical row, log the rest.

These tests target the *example*-level behaviour: canonical-row priority,
mod-time bucket boundaries, fuzzy threshold tuning, validation paths,
and the conservation invariant on small hand-picked inputs. Property 4
(``tests/properties/test_property_4_dedup.py``) already covers
conservation / one-canonical-per-cluster / idempotence / determinism on
random inputs; this file does NOT duplicate that universal pass.

Validates: Requirement 2.4.
Design: Component 2 External Ingestion Pipeline - Cross-source dedup.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from vsl.ingestion.dedup import (
    DEFAULT_MOD_TIME_BUCKET_SECONDS,
    cross_source_dedup,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _row(
    *,
    external_id: str,
    label: str = "xin_chao",
    signer: str = "s1",
    video: str | None = "clip01.mp4",
    keypoint: str | None = None,
    mod_time: float = 0.0,
    source: str | None = "multi_vsl",
) -> dict[str, Any]:
    """Build one synthetic manifest row.

    Defaults are tuned so two rows collide on every dedup key unless a
    test deliberately changes one field. Pass ``video=None`` together
    with ``keypoint=...`` to build a keypoint-only row (VOYA_VSL style).
    """
    row: dict[str, Any] = {
        "external_id": external_id,
        "label_normalized": label,
        "signer_id": signer,
        "mod_time": mod_time,
    }
    if source is not None:
        row["source_dataset"] = source
    if video is not None:
        row["video_path"] = f"/external/{source or 'unknown'}/{video}"
    if keypoint is not None:
        row["keypoint_path"] = f"/external/{source or 'unknown'}/{keypoint}"
    return row


def _ids(rows: list[dict[str, Any]]) -> list[str]:
    """Return ``external_id`` values in row order."""
    return [r["external_id"] for r in rows]


def _id_set(rows: list[dict[str, Any]]) -> set[str]:
    return {r["external_id"] for r in rows}


def _assert_conservation(
    inputs: list[dict[str, Any]],
    kept: list[dict[str, Any]],
    log: list[dict[str, Any]],
) -> None:
    """Every input row appears in exactly one of ``kept`` / ``log``.

    Compared by ``external_id``: the function never fabricates rows and
    never returns the same id in both outputs.
    """
    in_ids = _id_set(inputs)
    kept_ids = _id_set(kept)
    log_ids = _id_set(log)
    assert len(kept) + len(log) == len(inputs), (
        f"length conservation failed: |kept|={len(kept)}, |log|={len(log)}, "
        f"|input|={len(inputs)}"
    )
    assert kept_ids.isdisjoint(log_ids), (
        f"id(s) appear in both outputs: {kept_ids & log_ids}"
    )
    assert kept_ids | log_ids == in_ids, (
        f"output id set does not equal input id set; "
        f"missing={in_ids - (kept_ids | log_ids)}, "
        f"extra={(kept_ids | log_ids) - in_ids}"
    )


# ---------------------------------------------------------------------------
# 1. Two-row collision: priority winner is canonical
# ---------------------------------------------------------------------------


class TestTwoRowCollisionCanonical:
    """One ``local`` row + one ``multi_vsl`` row, identical otherwise."""

    def test_local_is_canonical_over_multi_vsl(self) -> None:
        rows = [
            _row(external_id="m", source="multi_vsl"),
            _row(external_id="L", source="local"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["L"]
        assert _ids(log) == ["m"]
        _assert_conservation(rows, kept, log)

    def test_works_regardless_of_input_order(self) -> None:
        # Same pair, swapped input order: still ``local`` wins.
        rows = [
            _row(external_id="L", source="local"),
            _row(external_id="m", source="multi_vsl"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["L"]
        assert _ids(log) == ["m"]
        _assert_conservation(rows, kept, log)


# ---------------------------------------------------------------------------
# 2. Three near-duplicate filenames collapse into one cluster
# ---------------------------------------------------------------------------


class TestThreeNearDuplicateFilenames:
    """Three near-duplicate filenames in one bucket → single cluster.

    Filenames chosen so every pair scores >= 90 on RapidFuzz
    ``token_set_ratio``:

        clip01.mp4  vs  clip-01.mp4  -> ~95
        clip01.mp4  vs  clip_01.mp4  -> ~95
        clip-01.mp4 vs  clip_01.mp4  -> ~91

    Note the comparator is case-sensitive; an upper-cased variant such
    as ``Clip_01.MP4`` would NOT cluster with the lower-case forms
    (~66), so all three filenames here use lower-case extensions.
    """

    def test_three_filenames_one_cluster_two_logged(self) -> None:
        rows = [
            _row(external_id="a", video="clip01.mp4", source="local"),
            _row(external_id="b", video="clip-01.mp4", source="multi_vsl"),
            _row(external_id="c", video="clip_01.mp4", source="vsl400"),
        ]
        kept, log = cross_source_dedup(rows)
        # ``local`` outranks the other two sources, so "a" survives.
        assert _ids(kept) == ["a"]
        assert sorted(_ids(log)) == ["b", "c"]
        _assert_conservation(rows, kept, log)


# ---------------------------------------------------------------------------
# 3. Different (label, signer) never merges
# ---------------------------------------------------------------------------


class TestDifferentBucketKeysNeverMerge:
    """Identical filenames with mismatching label or signer stay apart."""

    @pytest.mark.parametrize(
        "label_a,label_b,signer_a,signer_b",
        [
            # Different label, same signer.
            ("xin_chao", "cam_on", "s1", "s1"),
            # Same label, different signer.
            ("xin_chao", "xin_chao", "s1", "s2"),
            # Different on both axes.
            ("xin_chao", "cam_on", "s1", "s2"),
        ],
    )
    def test_label_or_signer_mismatch_keeps_rows_separate(
        self,
        label_a: str,
        label_b: str,
        signer_a: str,
        signer_b: str,
    ) -> None:
        rows = [
            _row(external_id="a", label=label_a, signer=signer_a,
                 video="clip01.mp4", source="local"),
            _row(external_id="b", label=label_b, signer=signer_b,
                 video="clip01.mp4", source="multi_vsl"),
        ]
        kept, log = cross_source_dedup(rows)
        assert sorted(_ids(kept)) == ["a", "b"]
        assert log == []
        _assert_conservation(rows, kept, log)


# ---------------------------------------------------------------------------
# 4. mod_time outside the bucket window never merges
# ---------------------------------------------------------------------------


class TestModTimeBucketBoundary:
    def test_mod_time_difference_above_bucket_keeps_rows_separate(self) -> None:
        # 0 → bucket 0, 3600 → bucket 1 with the default 3600 s window.
        rows = [
            _row(external_id="a", mod_time=0.0, source="local"),
            _row(
                external_id="b",
                mod_time=float(DEFAULT_MOD_TIME_BUCKET_SECONDS),
                source="multi_vsl",
            ),
        ]
        kept, log = cross_source_dedup(rows)
        assert sorted(_ids(kept)) == ["a", "b"]
        assert log == []
        _assert_conservation(rows, kept, log)

    def test_mod_time_difference_within_bucket_merges(self) -> None:
        # 10 and 3599 both land in bucket 0.
        rows = [
            _row(external_id="a", mod_time=10.0, source="local"),
            _row(external_id="b", mod_time=3599.0, source="multi_vsl"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["a"]
        assert _ids(log) == ["b"]
        _assert_conservation(rows, kept, log)

    def test_custom_bucket_width_changes_behaviour(self) -> None:
        # 60 s wide ⇒ mod_time=0 (bucket 0) and mod_time=120 (bucket 2)
        # do not merge; widen to 600 s and they do.
        rows = [
            _row(external_id="a", mod_time=0.0, source="local"),
            _row(external_id="b", mod_time=120.0, source="multi_vsl"),
        ]
        kept_narrow, log_narrow = cross_source_dedup(
            rows, mod_time_bucket_seconds=60
        )
        assert sorted(_ids(kept_narrow)) == ["a", "b"]
        assert log_narrow == []
        _assert_conservation(rows, kept_narrow, log_narrow)

        kept_wide, log_wide = cross_source_dedup(
            rows, mod_time_bucket_seconds=600
        )
        assert _ids(kept_wide) == ["a"]
        assert _ids(log_wide) == ["b"]
        _assert_conservation(rows, kept_wide, log_wide)


# ---------------------------------------------------------------------------
# 5. similarity_threshold=100 only merges exact filename matches
# ---------------------------------------------------------------------------


class TestStrictSimilarityThreshold:
    def test_threshold_100_merges_only_exact_filenames(self) -> None:
        # Three rows in the same bucket:
        #   "a" and "b" share the exact basename "clip01.mp4" ⇒ merge.
        #   "c" has the near-duplicate "clip-01.mp4" (~95) ⇒ stays
        #   separate at threshold=100.
        rows = [
            _row(external_id="a", video="clip01.mp4", source="local"),
            _row(external_id="b", video="clip01.mp4", source="multi_vsl"),
            _row(external_id="c", video="clip-01.mp4", source="multi_vsl"),
        ]
        kept, log = cross_source_dedup(rows, similarity_threshold=100)
        # ``local`` outranks ``multi_vsl`` so "a" wins the exact-match
        # cluster; "c" survives untouched.
        assert sorted(_ids(kept)) == ["a", "c"]
        assert _ids(log) == ["b"]
        _assert_conservation(rows, kept, log)

    def test_threshold_100_with_only_near_duplicates_merges_nothing(
        self,
    ) -> None:
        # No two filenames are byte-equal; with the strict threshold no
        # cluster forms even though all three would merge at 90.
        rows = [
            _row(external_id="a", video="clip01.mp4", source="local"),
            _row(external_id="b", video="clip-01.mp4", source="multi_vsl"),
            _row(external_id="c", video="clip_01.mp4", source="vsl400"),
        ]
        kept, log = cross_source_dedup(rows, similarity_threshold=100)
        assert sorted(_ids(kept)) == ["a", "b", "c"]
        assert log == []
        _assert_conservation(rows, kept, log)


# ---------------------------------------------------------------------------
# 6. Conservation invariant on a heterogeneous mix
# ---------------------------------------------------------------------------


class TestConservationOnMixedInput:
    """A mix of singletons, two-way, and three-way clusters."""

    def _mixed_rows(self) -> list[dict[str, Any]]:
        return [
            # Cluster 1: 3-way merge with a clear priority winner.
            _row(external_id="c1_local", video="clip01.mp4", source="local"),
            _row(external_id="c1_multi", video="clip-01.mp4", source="multi_vsl"),
            _row(external_id="c1_vsl", video="clip_01.mp4", source="vsl400"),
            # Cluster 2: 2-way merge in a different bucket.
            _row(external_id="c2_voya", video="clip02.mp4", signer="s2",
                 source="voya_vsl"),
            _row(external_id="c2_qip", video="clip-02.mp4", signer="s2",
                 source="qipedc"),
            # Singletons: no near-duplicate exists in their bucket.
            _row(external_id="s1", video="standalone.mp4", signer="s3",
                 source="multi_vsl"),
            _row(
                external_id="s2_off_bucket",
                video="clip01.mp4",
                signer="s1",
                mod_time=10_000.0,  # different bucket from cluster 1
                source="multi_vsl",
            ),
        ]

    def test_conservation_holds_on_mixed_input(self) -> None:
        rows = self._mixed_rows()
        kept, log = cross_source_dedup(rows)
        _assert_conservation(rows, kept, log)
        # And the canonical winners are the priority-correct rows.
        assert "c1_local" in _id_set(kept)
        assert "c2_voya" in _id_set(kept)
        assert {"s1", "s2_off_bucket"}.issubset(_id_set(kept))


# ---------------------------------------------------------------------------
# 7. Determinism: same input set, different order ⇒ same kept set
# ---------------------------------------------------------------------------


class TestDeterminismUnderShuffle:
    def _seed_rows(self) -> list[dict[str, Any]]:
        return [
            _row(external_id="aaa", video="clip01.mp4", source="qipedc"),
            _row(external_id="bbb", video="clip-01.mp4", source="multi_vsl"),
            _row(external_id="ccc", video="clip_01.mp4", source="local"),
            _row(
                external_id="ddd",
                video="other_clip.mp4",
                signer="s2",
                source="multi_vsl",
            ),
            _row(
                external_id="eee",
                video="other-clip.mp4",
                signer="s2",
                source="vsl400",
            ),
            _row(
                external_id="fff",
                video="solo.mp4",
                signer="s3",
                source="multi_vsl",
            ),
        ]

    def test_shuffled_input_yields_same_kept_set(self) -> None:
        rows = self._seed_rows()
        baseline_kept, _ = cross_source_dedup(rows)
        baseline_ids = _id_set(baseline_kept)

        rng = random.Random(0xC0FFEE)
        for _ in range(5):
            shuffled = rows.copy()
            rng.shuffle(shuffled)
            kept, log = cross_source_dedup(shuffled)
            assert _id_set(kept) == baseline_ids, (
                f"canonical selection drifted under shuffle:\n"
                f"  baseline = {sorted(baseline_ids)!r}\n"
                f"  shuffled = {sorted(_id_set(kept))!r}"
            )
            _assert_conservation(shuffled, kept, log)


# ---------------------------------------------------------------------------
# 8. Empty input
# ---------------------------------------------------------------------------


class TestEmptyInput:
    def test_empty_input_returns_two_empty_lists(self) -> None:
        kept, log = cross_source_dedup([])
        assert kept == []
        assert log == []


# ---------------------------------------------------------------------------
# 9. Single-row input
# ---------------------------------------------------------------------------


class TestSingleRowInput:
    def test_single_row_returns_unchanged_with_empty_log(self) -> None:
        rows = [_row(external_id="only", source="local")]
        kept, log = cross_source_dedup(rows)
        assert kept == rows
        # Same identity, not just equality: the function does not need
        # to copy a row that is not being merged.
        assert kept[0] is rows[0]
        assert log == []


# ---------------------------------------------------------------------------
# 10. Validation errors
# ---------------------------------------------------------------------------


class TestValidationErrors:
    @pytest.mark.parametrize(
        "missing_field",
        ["label_normalized", "signer_id", "mod_time"],
    )
    def test_missing_required_field_raises(self, missing_field: str) -> None:
        row = _row(external_id="x", source="local")
        del row[missing_field]
        with pytest.raises(ValueError, match=missing_field):
            cross_source_dedup([row])

    def test_missing_both_video_and_keypoint_path_raises(self) -> None:
        row = {
            "external_id": "x",
            "label_normalized": "y",
            "signer_id": "s",
            "mod_time": 0.0,
            "source_dataset": "local",
        }
        with pytest.raises(ValueError, match="video_path"):
            cross_source_dedup([row])

    @pytest.mark.parametrize(
        "bad_mod_time",
        ["not-numeric", "12abc", "", "NaN-ish"],
    )
    def test_non_numeric_mod_time_raises(self, bad_mod_time: str) -> None:
        row = _row(external_id="x", source="local")
        row["mod_time"] = bad_mod_time
        with pytest.raises(ValueError, match="non-numeric 'mod_time'"):
            cross_source_dedup([row])

    @pytest.mark.parametrize("bad_bucket", [0, -1, -3600])
    def test_non_positive_bucket_seconds_raises(self, bad_bucket: int) -> None:
        rows = [_row(external_id="x", source="local")]
        with pytest.raises(ValueError, match="mod_time_bucket_seconds"):
            cross_source_dedup(rows, mod_time_bucket_seconds=bad_bucket)


# ---------------------------------------------------------------------------
# 11. Canonical tie-break: same source ⇒ smaller external_id wins
# ---------------------------------------------------------------------------


class TestCanonicalTieBreak:
    def test_same_source_lex_smaller_external_id_is_canonical(self) -> None:
        rows = [
            _row(external_id="z_first", source="multi_vsl"),
            _row(external_id="a_second", source="multi_vsl"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["a_second"]
        assert _ids(log) == ["z_first"]
        _assert_conservation(rows, kept, log)

    def test_tie_break_holds_under_input_order_swap(self) -> None:
        # Reverse the input order: result must not change.
        rows = [
            _row(external_id="a_second", source="multi_vsl"),
            _row(external_id="z_first", source="multi_vsl"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["a_second"]
        assert _ids(log) == ["z_first"]
        _assert_conservation(rows, kept, log)


# ---------------------------------------------------------------------------
# 12. Keypoint-only rows participate in dedup
# ---------------------------------------------------------------------------


class TestKeypointOnlyRows:
    def test_two_keypoint_only_rows_with_matching_basename_merge(self) -> None:
        # Both rows expose only ``keypoint_path``; the comparator falls
        # back to it and the rows merge.
        rows = [
            _row(
                external_id="k1",
                video=None,
                keypoint="clip01.npz",
                source="voya_vsl",
            ),
            _row(
                external_id="k2",
                video=None,
                keypoint="clip-01.npz",
                source="multi_vsl",
            ),
        ]
        kept, log = cross_source_dedup(rows)
        # ``multi_vsl`` outranks ``voya_vsl`` ⇒ k2 is canonical.
        assert _ids(kept) == ["k2"]
        assert _ids(log) == ["k1"]
        _assert_conservation(rows, kept, log)

    def test_keypoint_only_row_clusters_with_video_only_row(self) -> None:
        # Mixed manifest: one video-only row from ``local``, one
        # keypoint-only row from ``voya_vsl`` that shares an
        # almost-identical basename. The fuzzy comparator only sees the
        # basenames, so cross-modality clustering is allowed and
        # ``local`` wins canonical selection.
        rows = [
            _row(external_id="v", video="clip01.mp4", source="local"),
            _row(
                external_id="k",
                video=None,
                keypoint="clip-01.mp4",  # extension matches on purpose
                source="voya_vsl",
            ),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["v"]
        assert _ids(log) == ["k"]
        _assert_conservation(rows, kept, log)
