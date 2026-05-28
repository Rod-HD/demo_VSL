"""Unit tests for :func:`vsl.curation.pipeline.deduplicate` (task 2.8).

Covers tasks.md task 2.8 (Phase 1 - Curation Pipeline):

* Drops duplicate ``(label_normalized, signer_id, video_filename)`` rows,
  keeping the first occurrence as canonical.
* Returns a removed-rows log carrying every dropped duplicate plus a
  ``dedup_key`` column summarising the matched key.
* Conservation: ``len(deduped) + len(removed_log) == len(input)``.
* Falls back to ``(label_normalized, video_filename)`` when ``signer_id``
  is missing from the input frame.
* Writes the removed-rows log to CSV when a path is supplied (under the
  project root, Requirement 11.6).

Validates: Requirement 1.4.
Design: Component 1 Curation Pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from vsl.common.paths import reports_dir
from vsl.curation.pipeline import DEDUP_KEY_COLUMNS, deduplicate


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


@pytest.fixture
def df_with_signer_duplicates() -> pd.DataFrame:
    """6-row table with two duplicate groups on the canonical key.

    Group A (3 rows): same ``(label_normalized, signer_id, video_filename)``.
    Group B (2 rows): same key, different signer than Group A.
    Plus 1 unique row that no other row matches.
    """
    return _make_df(
        [
            # Group A - canonical row, first occurrence kept.
            {
                "id": 1,
                "label": "xin chào",
                "signer_id": "S001",
                "video_filename": "D0001N.mp4",
            },
            # Group A - duplicate, dropped.
            {
                "id": 2,
                "label": "xin chào",
                "signer_id": "S001",
                "video_filename": "D0001N.mp4",
            },
            # Group A - duplicate via case/whitespace differing on raw
            # ``label`` but normalising to the same string. Dropped.
            {
                "id": 3,
                "label": "Xin   Chào",
                "signer_id": "S001",
                "video_filename": "D0001N.mp4",
            },
            # Group B - canonical row, first occurrence kept.
            {
                "id": 4,
                "label": "cảm ơn",
                "signer_id": "S002",
                "video_filename": "D0002N.mp4",
            },
            # Group B - duplicate, dropped.
            {
                "id": 5,
                "label": "cảm ơn",
                "signer_id": "S002",
                "video_filename": "D0002N.mp4",
            },
            # Unique row, kept.
            {
                "id": 6,
                "label": "tạm biệt",
                "signer_id": "S003",
                "video_filename": "D0003N.mp4",
            },
        ]
    )


# ---------------------------------------------------------------------------
# Core dedup behaviour
# ---------------------------------------------------------------------------


class TestDeduplicateBasic:
    def test_keeps_first_occurrence_per_group(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        deduped, removed = deduplicate(df_with_signer_duplicates)
        # 3 canonical rows survive: ids 1 (Group A), 4 (Group B), 6 (unique).
        assert sorted(deduped["id"].tolist()) == [1, 4, 6]
        # 3 duplicates removed: ids 2, 3, 5.
        assert sorted(removed["id"].tolist()) == [2, 3, 5]

    def test_conservation_property(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        # The two outputs must partition the input exactly.
        deduped, removed = deduplicate(df_with_signer_duplicates)
        assert len(deduped) + len(removed) == len(df_with_signer_duplicates)
        # Every input id appears in exactly one of the two outputs.
        all_ids = sorted(deduped["id"].tolist() + removed["id"].tolist())
        assert all_ids == sorted(df_with_signer_duplicates["id"].tolist())

    def test_index_is_reset_on_both_outputs(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        deduped, removed = deduplicate(df_with_signer_duplicates)
        assert list(deduped.index) == list(range(len(deduped)))
        assert list(removed.index) == list(range(len(removed)))

    def test_label_normalized_is_added_when_missing(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        deduped, removed = deduplicate(df_with_signer_duplicates)
        # The function is responsible for deriving ``label_normalized``
        # before deduplicating on it; verify that it surfaced in the
        # output.
        assert "label_normalized" in deduped.columns
        assert "label_normalized" in removed.columns
        # The ``Xin   Chào`` raw string must collapse to ``xin chào``.
        canonical_a = deduped.loc[deduped["id"] == 1, "label_normalized"].iloc[0]
        assert canonical_a == "xin chào"

    def test_no_duplicates_returns_empty_log(self) -> None:
        df = _make_df(
            [
                {
                    "id": 1,
                    "label": "a",
                    "signer_id": "S1",
                    "video_filename": "v1.mp4",
                },
                {
                    "id": 2,
                    "label": "b",
                    "signer_id": "S1",
                    "video_filename": "v2.mp4",
                },
            ]
        )
        deduped, removed = deduplicate(df)
        assert len(deduped) == 2
        assert len(removed) == 0
        # Schema stability: dedup_key column exists even on the empty log.
        assert "dedup_key" in removed.columns

    def test_all_duplicates_collapse_to_one(self) -> None:
        df = _make_df(
            [
                {"id": i, "label": "a", "signer_id": "S1", "video_filename": "v.mp4"}
                for i in range(1, 6)
            ]
        )
        deduped, removed = deduplicate(df)
        assert len(deduped) == 1
        assert len(removed) == 4
        # First-occurrence-kept means id=1 is canonical.
        assert deduped["id"].iloc[0] == 1


# ---------------------------------------------------------------------------
# Removed-log content
# ---------------------------------------------------------------------------


class TestDedupLogContent:
    def test_dedup_key_column_summarises_match(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        _, removed = deduplicate(df_with_signer_duplicates)
        assert "dedup_key" in removed.columns
        # Every removed row's dedup_key joins the three key components
        # with ``|`` (label_normalized | signer_id | video_filename).
        expected_keys = (
            removed[list(DEDUP_KEY_COLUMNS)].astype(str).agg("|".join, axis=1)
        )
        assert (removed["dedup_key"] == expected_keys).all()

    def test_dedup_key_groups_match_canonical_rows(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        # Every ``dedup_key`` in the removed log must correspond to a key
        # that actually has a canonical row in the deduped output. This is
        # the "every dropped row was dropped because of a kept row" check.
        deduped, removed = deduplicate(df_with_signer_duplicates)
        canonical_keys = set(
            deduped[list(DEDUP_KEY_COLUMNS)].astype(str).agg("|".join, axis=1)
        )
        removed_keys = set(removed["dedup_key"])
        assert removed_keys <= canonical_keys


# ---------------------------------------------------------------------------
# Missing signer_id fallback
# ---------------------------------------------------------------------------


class TestDeduplicateNoSignerId:
    def test_falls_back_to_label_and_filename(self) -> None:
        # Same label + filename, no signer_id column at all -> treated as
        # duplicates. This matches the local ``Dataset/label.xlsx`` which
        # does not carry a signer column.
        df = _make_df(
            [
                {"id": 1, "label": "xin chào", "video_filename": "D0001N.mp4"},
                {"id": 2, "label": "xin chào", "video_filename": "D0001N.mp4"},
                {"id": 3, "label": "cảm ơn", "video_filename": "D0002N.mp4"},
            ]
        )
        assert "signer_id" not in df.columns
        deduped, removed = deduplicate(df)
        assert sorted(deduped["id"].tolist()) == [1, 3]
        assert removed["id"].tolist() == [2]
        # Conservation still holds.
        assert len(deduped) + len(removed) == len(df)

    def test_dedup_key_omits_signer_id_when_absent(self) -> None:
        df = _make_df(
            [
                {"id": 1, "label": "x", "video_filename": "v.mp4"},
                {"id": 2, "label": "x", "video_filename": "v.mp4"},
            ]
        )
        _, removed = deduplicate(df)
        # The fallback key has only two components, so the joined string
        # has exactly one ``|``.
        assert removed["dedup_key"].iloc[0].count("|") == 1


# ---------------------------------------------------------------------------
# CSV writing
# ---------------------------------------------------------------------------


class TestDeduplicateLogCsv:
    def test_writes_csv_when_log_path_given(
        self, df_with_signer_duplicates: pd.DataFrame, tmp_path: Path
    ) -> None:
        # ``tmp_path`` is outside the project root, so to honour the
        # ``assert_under_root`` guard we route the test through the
        # project's reports directory using a unique filename.
        log_path = reports_dir() / "test_dedup_log_basic.csv"
        try:
            deduped, removed = deduplicate(
                df_with_signer_duplicates, log_path=log_path
            )
            assert log_path.exists()

            # Round-trip: the CSV must contain exactly the rows in the
            # in-memory removed log.
            on_disk = pd.read_csv(log_path, encoding="utf-8-sig")
            assert len(on_disk) == len(removed)
            assert sorted(on_disk["id"].tolist()) == sorted(removed["id"].tolist())
            # ``dedup_key`` survives the round-trip.
            assert "dedup_key" in on_disk.columns
            assert sorted(on_disk["dedup_key"].tolist()) == sorted(
                removed["dedup_key"].tolist()
            )
        finally:
            if log_path.exists():
                log_path.unlink()

    def test_creates_parent_directory_when_missing(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        # A nested directory under reports/ that does not yet exist; the
        # function must create it.
        nested = reports_dir() / "_pytest_dedup_nested"
        log_path = nested / "log.csv"
        try:
            deduplicate(df_with_signer_duplicates, log_path=log_path)
            assert log_path.exists()
        finally:
            if log_path.exists():
                log_path.unlink()
            if nested.exists():
                nested.rmdir()

    def test_no_file_written_when_log_path_is_none(
        self, df_with_signer_duplicates: pd.DataFrame
    ) -> None:
        # Sentinel filename that nothing in the project should touch; if
        # the function inadvertently wrote a CSV we would see it appear.
        sentinel = reports_dir() / "_pytest_dedup_should_not_exist.csv"
        if sentinel.exists():
            sentinel.unlink()
        deduplicate(df_with_signer_duplicates, log_path=None)
        assert not sentinel.exists()

    def test_rejects_log_path_outside_project_root(
        self, df_with_signer_duplicates: pd.DataFrame, tmp_path: Path
    ) -> None:
        # ``tmp_path`` is under the system temp directory, not under
        # PROJECT_ROOT, so writing to it must fail per Requirement 11.6.
        outside = tmp_path / "dedup_log.csv"
        with pytest.raises(ValueError, match="escapes project root"):
            deduplicate(df_with_signer_duplicates, log_path=outside)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestDeduplicateErrors:
    def test_raises_when_video_filename_missing(self) -> None:
        df = _make_df([{"id": 1, "label": "x", "signer_id": "S1"}])
        with pytest.raises(ValueError, match="video_filename"):
            deduplicate(df)

    def test_raises_when_neither_label_nor_label_normalized(self) -> None:
        df = _make_df([{"id": 1, "signer_id": "S1", "video_filename": "v.mp4"}])
        with pytest.raises(ValueError, match="label_normalized"):
            deduplicate(df)
