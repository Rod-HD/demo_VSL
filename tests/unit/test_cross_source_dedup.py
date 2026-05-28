"""Unit tests for :func:`vsl.ingestion.dedup.cross_source_dedup` (task 3.7).

Covers tasks.md task 3.7 (Phase 2 - External Dataset Integration):

    Group on ``(label_normalized, signer_id, filename_basename,
    mod_time_bucket)`` with RapidFuzz token-set ratio >= 90; keep one
    canonical row, log the rest.

These cases pin down the *example*-level behaviour of the dedup
function. Property 4 (`tests/properties/test_property_4_dedup.py`)
covers the universal multiset-conservation invariant; this file targets
specific cases that are easy to read and that surface regressions in
canonical-row selection, the mod-time bucket boundary, and the fuzzy
threshold.

Validates: Requirement 2.4.
Design: Component 2 External Ingestion Pipeline - Cross-source dedup.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from vsl.ingestion.dedup import (
    DEFAULT_MOD_TIME_BUCKET_SECONDS,
    DEFAULT_SIMILARITY_THRESHOLD,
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
    video: str = "clip_001.mp4",
    mod_time: float = 0.0,
    source: str = "multi_vsl",
) -> dict[str, Any]:
    """Build one synthetic manifest row with sane defaults.

    The defaults are tuned so two rows with the same key collide unless
    the test deliberately changes one of the fields. Every keyword
    argument corresponds to a field consumed by
    :func:`cross_source_dedup`.
    """
    return {
        "external_id": external_id,
        "label_normalized": label,
        "signer_id": signer,
        "video_path": f"/external/{source}/{video}",
        "mod_time": mod_time,
        "source_dataset": source,
    }


def _ids(rows: list[dict[str, Any]]) -> list[str]:
    """Return ``external_id`` values in row order (preserves duplicates)."""
    return [r["external_id"] for r in rows]


# ---------------------------------------------------------------------------
# 1. Empty / no-duplicate baselines
# ---------------------------------------------------------------------------


class TestNoDuplicates:
    def test_empty_input_returns_empty_outputs(self) -> None:
        kept, log = cross_source_dedup([])
        assert kept == []
        assert log == []

    def test_single_source_no_duplicates_round_trips_unchanged(self) -> None:
        # Three rows from a single source, all with distinct
        # ``video_path`` basenames whose token_set_ratio against each
        # other is well below 90. Nothing should merge.
        rows = [
            _row(external_id="a", video="clip_001.mp4"),
            _row(external_id="b", video="totally_different.mp4"),
            _row(external_id="c", video="another_unrelated_name.mp4"),
        ]
        kept, log = cross_source_dedup(rows)
        # Output is the input, in input order, with no removals.
        assert _ids(kept) == ["a", "b", "c"]
        assert log == []
        # The function must not mutate the input dicts.
        for original, returned in zip(rows, kept, strict=True):
            assert returned is original


# ---------------------------------------------------------------------------
# 2. Cross-source merge with priority-based canonical selection
# ---------------------------------------------------------------------------


class TestCrossSourceMerge:
    def test_local_wins_over_multi_vsl_for_identical_row(self) -> None:
        # Same label + signer + filename + mod_time, two sources.
        # ``local`` outranks ``multi_vsl`` so the local row is the
        # canonical kept row.
        rows = [
            _row(external_id="m", source="multi_vsl"),
            _row(external_id="L", source="local"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["L"]
        assert _ids(log) == ["m"]
        # The dedup_reason references the canonical row's external_id.
        assert "external_id='L'" in log[0]["dedup_reason"]

    def test_priority_chain_local_multi_vsl400_voya_qipedc(self) -> None:
        # All five sources collide on the same exact key. Only the
        # highest-priority survivor (``local``) should be kept.
        rows = [
            _row(external_id="q", source="qipedc"),
            _row(external_id="v", source="voya_vsl"),
            _row(external_id="x", source="vsl400"),
            _row(external_id="m", source="multi_vsl"),
            _row(external_id="L", source="local"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["L"]
        assert sorted(_ids(log)) == ["m", "q", "v", "x"]

    def test_external_id_lex_breaks_priority_ties_for_determinism(self) -> None:
        # Two rows from the *same* source ⇒ priority is tied; the
        # lexicographically smallest ``external_id`` wins so the
        # selection is deterministic.
        rows = [
            _row(external_id="z_first", source="multi_vsl"),
            _row(external_id="a_second", source="multi_vsl"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["a_second"]
        assert _ids(log) == ["z_first"]


# ---------------------------------------------------------------------------
# 3. Fuzzy threshold behaviour
# ---------------------------------------------------------------------------


class TestFuzzyThreshold:
    def test_token_set_ratio_at_or_above_threshold_merges(self) -> None:
        # ``clip_001.mp4`` vs ``clip-001.mp4`` is ~91.7 with RapidFuzz
        # token_set_ratio (above the 90-default), so the rows merge into
        # one cluster despite being from different sources.
        rows = [
            _row(external_id="m", video="clip_001.mp4", source="multi_vsl"),
            _row(external_id="L", video="clip-001.mp4", source="local"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["L"]
        assert _ids(log) == ["m"]
        assert "token_set_ratio=" in log[0]["dedup_reason"]

    def test_token_set_ratio_below_threshold_kept_separate(self) -> None:
        # ``clip_001.mp4`` vs ``clip_999.mp4`` is ~75 (well below 90),
        # so the rows must stay as two separate kept rows.
        rows = [
            _row(external_id="m", video="clip_001.mp4", source="multi_vsl"),
            _row(external_id="L", video="clip_999.mp4", source="local"),
        ]
        kept, log = cross_source_dedup(rows)
        assert sorted(_ids(kept)) == ["L", "m"]
        assert log == []

    def test_threshold_can_be_lowered_to_force_merge(self) -> None:
        # The same 75-ratio pair as the previous test, but with a
        # ``similarity_threshold=70`` override, *should* merge. Locks
        # in that the threshold parameter is wired through.
        rows = [
            _row(external_id="m", video="clip_001.mp4", source="multi_vsl"),
            _row(external_id="L", video="clip_999.mp4", source="local"),
        ]
        kept, log = cross_source_dedup(rows, similarity_threshold=70)
        assert _ids(kept) == ["L"]
        assert _ids(log) == ["m"]


# ---------------------------------------------------------------------------
# 4. Modification-time bucketing
# ---------------------------------------------------------------------------


class TestModTimeBucket:
    def test_same_bucket_merges(self) -> None:
        # Both timestamps fall into bucket 0 with the default 3600 s
        # window, so the rows merge.
        rows = [
            _row(external_id="m", mod_time=10.0, source="multi_vsl"),
            _row(external_id="L", mod_time=3599.0, source="local"),
        ]
        kept, log = cross_source_dedup(rows)
        assert _ids(kept) == ["L"]
        assert _ids(log) == ["m"]

    def test_mod_time_in_different_buckets_does_not_merge(self) -> None:
        # 0 → bucket 0; 3600 → bucket 1. Different buckets, so even
        # though every other field matches the rows are kept apart.
        rows = [
            _row(external_id="m", mod_time=0.0, source="multi_vsl"),
            _row(external_id="L", mod_time=float(DEFAULT_MOD_TIME_BUCKET_SECONDS),
                 source="local"),
        ]
        kept, log = cross_source_dedup(rows)
        assert sorted(_ids(kept)) == ["L", "m"]
        assert log == []

    def test_custom_bucket_width_is_respected(self) -> None:
        # 60 s bucket: mod_time=0 → bucket 0, mod_time=120 → bucket 2.
        # They must NOT merge.
        rows = [
            _row(external_id="m", mod_time=0.0, source="multi_vsl"),
            _row(external_id="L", mod_time=120.0, source="local"),
        ]
        kept_a, log_a = cross_source_dedup(rows, mod_time_bucket_seconds=60)
        assert sorted(_ids(kept_a)) == ["L", "m"]
        assert log_a == []

        # 600 s bucket: both fall into bucket 0 ⇒ they merge.
        kept_b, log_b = cross_source_dedup(rows, mod_time_bucket_seconds=600)
        assert _ids(kept_b) == ["L"]
        assert _ids(log_b) == ["m"]


# ---------------------------------------------------------------------------
# 5. Determinism under input permutation
# ---------------------------------------------------------------------------


class TestDeterminism:
    def _build_dataset(self) -> list[dict[str, Any]]:
        # A mixture of: a 3-way merge cluster with a clear priority
        # winner, a 2-way fuzzy-only cluster, and two singletons. Wide
        # enough that shuffling actually exercises the canonical-row
        # tie-break logic.
        return [
            _row(external_id="aaa", video="clip_001.mp4", source="qipedc"),
            _row(external_id="bbb", video="clip-001.mp4", source="multi_vsl"),
            _row(external_id="ccc", video="clip_001.MP4", source="local"),
            _row(external_id="ddd", video="other_clip.mp4", signer="s2",
                 source="multi_vsl"),
            _row(external_id="eee", video="other-clip.mp4", signer="s2",
                 source="vsl400"),
            _row(external_id="fff", video="solo.mp4", signer="s3",
                 source="multi_vsl"),
            _row(external_id="ggg", video="solo_other.mp4", signer="s3",
                 mod_time=99999.0, source="multi_vsl"),
        ]

    def test_shuffled_input_produces_identical_canonical_selection(self) -> None:
        rows = self._build_dataset()
        baseline_kept, baseline_log = cross_source_dedup(rows)

        rng = random.Random(0xC0FFEE)
        for _ in range(5):
            shuffled = rows.copy()
            rng.shuffle(shuffled)
            kept, log = cross_source_dedup(shuffled)

            # Sort by external_id so we compare *sets* of canonical and
            # logged rows; the function's row order may legitimately
            # follow input order, which differs between runs.
            kept_sorted = sorted(kept, key=lambda r: r["external_id"])
            baseline_kept_sorted = sorted(
                baseline_kept, key=lambda r: r["external_id"]
            )
            assert kept_sorted == baseline_kept_sorted, (
                f"canonical selection drifted under shuffle:\n"
                f"  baseline = {_ids(baseline_kept_sorted)!r}\n"
                f"  shuffled = {_ids(kept_sorted)!r}"
            )

            log_sorted = sorted(log, key=lambda r: r["external_id"])
            baseline_log_sorted = sorted(
                baseline_log, key=lambda r: r["external_id"]
            )
            # ``dedup_reason`` includes the canonical's external_id; if
            # canonical selection is stable, the reasons must match too.
            assert log_sorted == baseline_log_sorted

    def test_repeated_calls_on_same_input_produce_identical_outputs(self) -> None:
        rows = self._build_dataset()
        a_kept, a_log = cross_source_dedup(rows)
        b_kept, b_log = cross_source_dedup(rows)
        # Equal in row content *and* order: the function does not depend
        # on dict iteration order or any external state.
        assert a_kept == b_kept
        assert a_log == b_log


# ---------------------------------------------------------------------------
# 6. Constants and contract
# ---------------------------------------------------------------------------


class TestConstants:
    def test_default_threshold_is_90(self) -> None:
        # The design contract pins the threshold at 90; downstream tests
        # rely on this default.
        assert DEFAULT_SIMILARITY_THRESHOLD == 90

    def test_default_bucket_is_one_hour(self) -> None:
        assert DEFAULT_MOD_TIME_BUCKET_SECONDS == 3600


# ---------------------------------------------------------------------------
# 7. Error paths
# ---------------------------------------------------------------------------


class TestErrors:
    def test_rejects_non_positive_bucket_seconds(self) -> None:
        with pytest.raises(ValueError, match="mod_time_bucket_seconds"):
            cross_source_dedup([_row(external_id="x")], mod_time_bucket_seconds=0)

    def test_rejects_row_missing_required_field(self) -> None:
        bad = {"external_id": "x", "video_path": "/v.mp4", "mod_time": 0.0}
        # Missing ``label_normalized`` and ``signer_id``.
        with pytest.raises(ValueError, match="label_normalized"):
            cross_source_dedup([bad])

    def test_rejects_row_with_no_video_or_keypoint_path(self) -> None:
        bad = {
            "external_id": "x",
            "label_normalized": "y",
            "signer_id": "s",
            "mod_time": 0.0,
        }
        with pytest.raises(ValueError, match="video_path"):
            cross_source_dedup([bad])

    def test_keypoint_path_is_used_as_fallback_basename(self) -> None:
        # VOYA_VSL-style keypoint-only rows must still participate in
        # dedup. Two rows sharing the same keypoint basename should
        # merge.
        rows = [
            {
                "external_id": "k1",
                "label_normalized": "xin_chao",
                "signer_id": "s1",
                "keypoint_path": "/external/voya/clip_001.npz",
                "mod_time": 0.0,
                "source_dataset": "voya_vsl",
            },
            {
                "external_id": "k2",
                "label_normalized": "xin_chao",
                "signer_id": "s1",
                "keypoint_path": "/external/voya/clip-001.npz",
                "mod_time": 0.0,
                "source_dataset": "multi_vsl",
            },
        ]
        kept, log = cross_source_dedup(rows)
        # ``multi_vsl`` outranks ``voya_vsl`` so k2 is the canonical row.
        assert _ids(kept) == ["k2"]
        assert _ids(log) == ["k1"]
