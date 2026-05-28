"""Unit tests for :mod:`vsl.curation.pipeline` (task 2.4).

Covers tasks.md task 2.4 (Phase 1 - Curation Pipeline):

* :func:`build_nam_vocabulary` returns the unique ``label_normalized`` set
  for ``region == "Nam"`` rows.
* :func:`filter_nam_and_chung_overlap` keeps Nam rows plus Chung rows whose
  label is in the Nam vocabulary; drops Bac, Trung, and non-overlap Chung.
* :func:`assign_label_class_idx` assigns indices in lexicographic order and
  is deterministic across runs.
* :func:`assert_vocab_size` raises on a mismatch.
* :func:`add_label_normalized` derives the column from ``label`` when
  missing.
* Integration test against the real ``Dataset/label.xlsx`` pins the
  546-class vocabulary count.

Validates: Requirements 1.2, 1.5.
Design: Component 1 Curation Pipeline.
"""

from __future__ import annotations

import pandas as pd
import pytest

from vsl.common.paths import PROJECT_ROOT
from vsl.curation.label_xlsx_parser import parse_label_xlsx
from vsl.curation.pipeline import (
    EXPECTED_NAM_VOCAB_SIZE,
    add_label_normalized,
    assert_vocab_size,
    assign_label_class_idx,
    build_nam_vocabulary,
    filter_nam_and_chung_overlap,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _make_df(rows: list[dict]) -> pd.DataFrame:
    """Construct a small synthetic DataFrame with the curation contract columns."""
    return pd.DataFrame(rows)


@pytest.fixture
def small_df() -> pd.DataFrame:
    """A 7-row table covering Nam, Chung-overlap, Chung-non-overlap, Bac, Trung."""
    return _make_df(
        [
            # Nam rows (vocabulary source).
            {"id": 1, "label": "xin chào", "region": "Nam", "video_filename": "D0001N.mp4"},
            {"id": 2, "label": "cảm ơn", "region": "Nam", "video_filename": "D0002N.mp4"},
            {"id": 3, "label": "tạm biệt", "region": "Nam", "video_filename": "D0003N.mp4"},
            # Chung row whose label IS in the Nam vocabulary -> retained.
            {"id": 4, "label": "xin chào", "region": "Chung", "video_filename": "D0004.mp4"},
            # Chung row whose label is NOT in the Nam vocabulary -> dropped.
            {"id": 5, "label": "địa chỉ", "region": "Chung", "video_filename": "D0005.mp4"},
            # Bac row -> always dropped.
            {"id": 6, "label": "xin chào", "region": "Bac", "video_filename": "D0006B.mp4"},
            # Trung row -> always dropped.
            {"id": 7, "label": "cảm ơn", "region": "Trung", "video_filename": "D0007T.mp4"},
        ]
    )


# ---------------------------------------------------------------------------
# add_label_normalized
# ---------------------------------------------------------------------------


class TestAddLabelNormalized:
    def test_derives_when_missing(self) -> None:
        df = _make_df([{"id": 1, "label": "  Xin   Chào  ", "region": "Nam"}])
        out = add_label_normalized(df)
        assert "label_normalized" in out.columns
        # NFC + strip + collapse + ASCII-lowercase. Vietnamese diacritics
        # survive untouched.
        assert out["label_normalized"].iloc[0] == "xin chào"

    def test_returns_input_when_already_present(self) -> None:
        df = _make_df(
            [{"id": 1, "label": "Foo", "region": "Nam", "label_normalized": "foo"}]
        )
        out = add_label_normalized(df)
        # The function must not recompute when the column is present;
        # pre-existing values are kept verbatim.
        assert out["label_normalized"].iloc[0] == "foo"
        # Same object returned (no copy on the no-op path).
        assert out is df

    def test_raises_when_neither_column_present(self) -> None:
        df = _make_df([{"id": 1, "region": "Nam"}])
        with pytest.raises(ValueError, match="label_normalized"):
            add_label_normalized(df)


# ---------------------------------------------------------------------------
# build_nam_vocabulary
# ---------------------------------------------------------------------------


class TestBuildNamVocabulary:
    def test_returns_unique_normalized_labels_for_nam(self, small_df: pd.DataFrame) -> None:
        vocab = build_nam_vocabulary(small_df)
        assert vocab == {"xin chào", "cảm ơn", "tạm biệt"}

    def test_dedupes_when_two_nam_rows_share_label(self) -> None:
        # The real-world 547-vs-546 case: two Nam rows collapse to one
        # canonical normalized label.
        df = _make_df(
            [
                {"id": 1, "label": "Xin chào", "region": "Nam"},
                {"id": 2, "label": "xin  chào", "region": "Nam"},
                {"id": 3, "label": "cảm ơn", "region": "Nam"},
            ]
        )
        vocab = build_nam_vocabulary(df)
        assert vocab == {"xin chào", "cảm ơn"}

    def test_ignores_non_nam_rows(self, small_df: pd.DataFrame) -> None:
        vocab = build_nam_vocabulary(small_df)
        # ``địa chỉ`` only appears as Chung; it must not be in the vocabulary.
        assert "địa chỉ" not in vocab

    def test_works_with_pre_normalized_input(self) -> None:
        df = _make_df(
            [
                {"id": 1, "label": "X", "region": "Nam", "label_normalized": "a"},
                {"id": 2, "label": "Y", "region": "Nam", "label_normalized": "b"},
            ]
        )
        vocab = build_nam_vocabulary(df)
        assert vocab == {"a", "b"}

    def test_raises_when_region_missing(self) -> None:
        df = _make_df([{"id": 1, "label": "x"}])
        with pytest.raises(ValueError, match="region"):
            build_nam_vocabulary(df)

    def test_empty_when_no_nam_rows(self) -> None:
        df = _make_df([{"id": 1, "label": "x", "region": "Bac"}])
        assert build_nam_vocabulary(df) == set()


# ---------------------------------------------------------------------------
# filter_nam_and_chung_overlap
# ---------------------------------------------------------------------------


class TestFilterNamAndChungOverlap:
    def test_retains_nam_and_chung_overlap_drops_others(
        self, small_df: pd.DataFrame
    ) -> None:
        vocab = build_nam_vocabulary(small_df)
        out = filter_nam_and_chung_overlap(small_df, vocab)

        # Three Nam rows + one Chung-overlap row = 4 rows retained.
        assert len(out) == 4
        ids = sorted(out["id"].tolist())
        assert ids == [1, 2, 3, 4]

        # No Bac, Trung, or non-overlap Chung in the output.
        regions = set(out["region"].unique())
        assert regions <= {"Nam", "Chung"}
        assert "Bac" not in regions
        assert "Trung" not in regions
        # The Chung row that survived is the one whose label is in vocab.
        assert (out.loc[out["region"] == "Chung", "label_normalized"] == "xin chào").all()

    def test_index_is_reset(self, small_df: pd.DataFrame) -> None:
        vocab = build_nam_vocabulary(small_df)
        # Shuffle the input to give it a non-contiguous index after filtering.
        shuffled = small_df.sample(frac=1, random_state=0)
        out = filter_nam_and_chung_overlap(shuffled, vocab)
        assert list(out.index) == list(range(len(out)))

    def test_drops_chung_when_label_not_in_vocab(self) -> None:
        df = _make_df(
            [
                {"id": 1, "label": "xin chào", "region": "Nam"},
                {"id": 2, "label": "không thuộc", "region": "Chung"},
            ]
        )
        vocab = build_nam_vocabulary(df)
        out = filter_nam_and_chung_overlap(df, vocab)
        assert out["id"].tolist() == [1]

    def test_empty_vocab_keeps_only_nam_rows(self) -> None:
        # When the vocabulary is empty no Chung row can match, so only Nam
        # rows survive. (This is a degenerate but well-defined case.)
        df = _make_df(
            [
                {"id": 1, "label": "x", "region": "Nam"},
                {"id": 2, "label": "x", "region": "Chung"},
            ]
        )
        out = filter_nam_and_chung_overlap(df, set())
        assert out["id"].tolist() == [1]

    def test_raises_when_region_missing(self) -> None:
        df = _make_df([{"id": 1, "label": "x"}])
        with pytest.raises(ValueError, match="region"):
            filter_nam_and_chung_overlap(df, set())


# ---------------------------------------------------------------------------
# assign_label_class_idx
# ---------------------------------------------------------------------------


class TestAssignLabelClassIdx:
    def test_indices_follow_lexicographic_sort(self) -> None:
        df = _make_df(
            [
                {"id": 1, "label": "xin chào", "region": "Nam"},
                {"id": 2, "label": "cảm ơn", "region": "Nam"},
                {"id": 3, "label": "tạm biệt", "region": "Nam"},
            ]
        )
        vocab = build_nam_vocabulary(df)
        out = assign_label_class_idx(df, vocab)

        sorted_vocab = sorted(vocab)
        # Build expected by mapping each row's label_normalized through the
        # sorted vocabulary; this is the contract callers rely on.
        expected = [sorted_vocab.index(s) for s in out["label_normalized"]]
        assert out["label_class_idx"].tolist() == expected

        # Indices fall in the contiguous [0, len(vocab)) range.
        assert set(out["label_class_idx"]) <= set(range(len(vocab)))
        assert out["label_class_idx"].dtype == "int64"

    def test_deterministic_across_runs(self) -> None:
        # Two independent calls with the same vocabulary must produce the
        # same indices, regardless of the iteration order of the input set.
        df = _make_df(
            [
                {"id": 1, "label": "b", "region": "Nam"},
                {"id": 2, "label": "a", "region": "Nam"},
                {"id": 3, "label": "c", "region": "Nam"},
            ]
        )
        vocab1 = {"a", "b", "c"}
        vocab2 = set(reversed(["a", "b", "c"]))  # different insertion order
        out1 = assign_label_class_idx(df, vocab1)
        out2 = assign_label_class_idx(df, vocab2)
        assert out1["label_class_idx"].tolist() == out2["label_class_idx"].tolist()
        # Spot-check the lexicographic mapping: 'a'->0, 'b'->1, 'c'->2.
        idx_for = dict(zip(out1["label_normalized"], out1["label_class_idx"]))
        assert idx_for["a"] == 0
        assert idx_for["b"] == 1
        assert idx_for["c"] == 2

    def test_indices_independent_of_input_row_order(self) -> None:
        df = _make_df(
            [
                {"id": 1, "label": "a", "region": "Nam"},
                {"id": 2, "label": "b", "region": "Nam"},
                {"id": 3, "label": "c", "region": "Nam"},
            ]
        )
        vocab = build_nam_vocabulary(df)
        out_original = assign_label_class_idx(df, vocab)
        out_shuffled = assign_label_class_idx(
            df.sample(frac=1, random_state=42).reset_index(drop=True), vocab
        )
        # For any given label, the assigned index is the same regardless of
        # row order.
        idx_original = dict(
            zip(out_original["label_normalized"], out_original["label_class_idx"])
        )
        idx_shuffled = dict(
            zip(out_shuffled["label_normalized"], out_shuffled["label_class_idx"])
        )
        assert idx_original == idx_shuffled

    def test_raises_on_label_outside_vocabulary(self) -> None:
        df = _make_df(
            [
                {"id": 1, "label": "a", "region": "Nam"},
                {"id": 2, "label": "z", "region": "Nam"},
            ]
        )
        with pytest.raises(ValueError, match="not present in vocabulary"):
            assign_label_class_idx(df, {"a"})

    def test_raises_on_empty_vocabulary(self) -> None:
        df = _make_df([{"id": 1, "label": "a", "region": "Nam"}])
        with pytest.raises(ValueError, match="empty vocabulary"):
            assign_label_class_idx(df, set())


# ---------------------------------------------------------------------------
# assert_vocab_size
# ---------------------------------------------------------------------------


class TestAssertVocabSize:
    def test_passes_at_default_546(self) -> None:
        # Synthetic 546-element vocabulary; the test only cares about size.
        vocab = {f"label-{i}" for i in range(EXPECTED_NAM_VOCAB_SIZE)}
        # No exception expected.
        assert_vocab_size(vocab)

    def test_passes_with_explicit_expected(self) -> None:
        assert_vocab_size({"a", "b", "c"}, expected=3)

    def test_raises_on_undersize(self) -> None:
        with pytest.raises(ValueError, match="expected 546, got 2"):
            assert_vocab_size({"a", "b"})

    def test_raises_on_oversize(self) -> None:
        with pytest.raises(ValueError, match="expected 3, got 4"):
            assert_vocab_size({"a", "b", "c", "d"}, expected=3)

    def test_raises_on_empty(self) -> None:
        with pytest.raises(ValueError, match="expected 546, got 0"):
            assert_vocab_size(set())


# ---------------------------------------------------------------------------
# Integration test against the real Dataset/label.xlsx
# ---------------------------------------------------------------------------


REAL_XLSX = PROJECT_ROOT / "Dataset" / "label.xlsx"


@pytest.mark.integration
@pytest.mark.skipif(not REAL_XLSX.exists(), reason="Dataset/label.xlsx not present")
class TestRealNamVocabulary:
    """End-to-end: parse real xlsx, build vocab, filter, assign indices.

    Pins the canonical 546-class size from Requirement 1.5 / design
    Component 1, and the 547-vs-546 collapse expected from the upstream
    spreadsheet (at least 2 Nam rows share the same canonical label).
    """

    @pytest.fixture(scope="class")
    def df(self) -> pd.DataFrame:
        return parse_label_xlsx(REAL_XLSX)

    def test_nam_vocabulary_is_546(self, df: pd.DataFrame) -> None:
        vocab = build_nam_vocabulary(df)
        # The canonical Phase 1 contract: 546 unique normalized labels.
        assert len(vocab) == EXPECTED_NAM_VOCAB_SIZE
        # Sanity: assert_vocab_size at default expected accepts it.
        assert_vocab_size(vocab)

    def test_nam_row_count_collapses_from_547_to_546(self, df: pd.DataFrame) -> None:
        # Confirms the 547-on-disk-videos -> 546-class collapse documented
        # in pipeline.py: at least 2 Nam rows share the same canonical
        # label.
        df_norm = add_label_normalized(df)
        n_nam_rows = int((df_norm["region"] == "Nam").sum())
        n_unique = df_norm.loc[df_norm["region"] == "Nam", "label_normalized"].nunique()
        assert n_nam_rows == 547
        assert n_unique == EXPECTED_NAM_VOCAB_SIZE
        assert n_nam_rows - n_unique >= 1

    def test_filter_retains_nam_and_chung_overlap(self, df: pd.DataFrame) -> None:
        vocab = build_nam_vocabulary(df)
        out = filter_nam_and_chung_overlap(df, vocab)
        regions = set(out["region"].unique())
        assert regions <= {"Nam", "Chung"}
        # Every Nam row from the input must be retained.
        n_nam_in_input = int((df["region"] == "Nam").sum())
        n_nam_in_output = int((out["region"] == "Nam").sum())
        assert n_nam_in_output == n_nam_in_input

    def test_assign_label_class_idx_covers_full_vocab(self, df: pd.DataFrame) -> None:
        vocab = build_nam_vocabulary(df)
        filtered = filter_nam_and_chung_overlap(df, vocab)
        indexed = assign_label_class_idx(filtered, vocab)
        # Every class index falls in [0, 546) and at least one row hits
        # every class (since every Nam-vocabulary entry came from a Nam row).
        assert indexed["label_class_idx"].min() == 0
        assert indexed["label_class_idx"].max() == EXPECTED_NAM_VOCAB_SIZE - 1
        assert indexed["label_class_idx"].nunique() == EXPECTED_NAM_VOCAB_SIZE
