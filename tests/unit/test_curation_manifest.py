"""Unit tests for :func:`vsl.curation.pipeline.emit_curated_manifest` (task 2.9).

Covers tasks.md task 2.9 (Phase 1 - Curation Pipeline):

* :func:`emit_curated_manifest` writes a Parquet manifest with the schema
  declared in design.md "Data Models" -> "Curated Local Manifest" and
  embeds ``manifest_hash`` (xxhash3_64) on every row.
* The hash is reproducible: writing the same logical input twice yields
  the same ``manifest_hash`` value.
* The hash is independent of input row order (sort by ``sample_id``
  before hashing) and independent of the hash column itself (excluded
  from the hashed bytes).
* :func:`assert_class_coverage` raises :class:`ValueError` listing every
  class with no resolvable video.
* Integration test against the real ``Dataset/`` materialises the
  ``data/manifests/nam_546_local.parquet`` file as a local audit manifest:
  546 labels, 560 retained rows, 47 videos currently present on disk.

Validates: Requirements 1.5, 1.6.
Design: Component 1 Curation Pipeline, Data Models.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from vsl.common.manifests import compute_manifest_hash, read_parquet
from vsl.common.paths import PROJECT_ROOT, manifests_dir
from vsl.curation.label_xlsx_parser import parse_label_xlsx
from vsl.curation.pipeline import (
    DEFAULT_SIGNER_ID,
    DEFAULT_SOURCE_DATASET,
    DEFAULT_VIDEO_ROOT,
    EXPECTED_NAM_VOCAB_SIZE,
    MANIFEST_SCHEMA_COLUMNS,
    add_label_normalized,
    assert_class_coverage,
    assign_label_class_idx,
    build_nam_vocabulary,
    deduplicate,
    emit_curated_manifest,
    filter_nam_and_chung_overlap,
    resolve_video_paths,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures: a small "curated" frame ready for the emitter
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_video_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Temp video root under the project root with three real video stubs.

    Mirrors the convention from ``test_curation_missing_files.py``: the
    directory must live under ``PROJECT_ROOT`` so :func:`resolve_video_paths`
    -> :func:`assert_under_root` accepts it.
    """
    base = tmp_path_factory.mktemp("manifest_root", numbered=True)
    target = PROJECT_ROOT / "runs" / "_test" / base.name
    target.mkdir(parents=True, exist_ok=True)
    for fname in ("D0001N.mp4", "D0002N.mp4", "D0003N.mp4"):
        (target / fname).write_bytes(b"")
    yield target
    for p in target.iterdir():
        try:
            p.unlink()
        except OSError:
            pass
    try:
        target.rmdir()
    except OSError:
        pass


@pytest.fixture
def curated_df(synthetic_video_root: Path) -> pd.DataFrame:
    """3-row curated DataFrame ready to be emitted as a manifest.

    Three Nam rows that form a complete vocabulary; all three videos exist
    on disk so :func:`assert_class_coverage` passes by construction.
    """
    df = pd.DataFrame(
        [
            {"id": 1, "label": "xin chào", "region": "Nam", "video_filename": "D0001N.mp4"},
            {"id": 2, "label": "cảm ơn", "region": "Nam", "video_filename": "D0002N.mp4"},
            {"id": 3, "label": "tạm biệt", "region": "Nam", "video_filename": "D0003N.mp4"},
        ]
    )
    vocab = build_nam_vocabulary(df)
    df = filter_nam_and_chung_overlap(df, vocab)
    df = assign_label_class_idx(df, vocab)
    df = resolve_video_paths(df, synthetic_video_root)
    return df


@pytest.fixture
def manifest_path() -> Path:
    """Per-test manifest path under the project root, cleaned up after."""
    path = PROJECT_ROOT / "runs" / "_test" / "manifest_emit" / "nam_test.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    yield path
    if path.exists():
        path.unlink()
    try:
        path.parent.rmdir()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# emit_curated_manifest - schema and round-trip
# ---------------------------------------------------------------------------


class TestEmitCuratedManifestSchema:
    def test_writes_parquet_at_requested_path(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        written, manifest_hash = emit_curated_manifest(curated_df, manifest_path)
        assert written == manifest_path.resolve()
        assert written.is_file()
        # ``manifest_hash`` is a 16-char lowercase hex (xxh3_64 digest).
        assert isinstance(manifest_hash, str)
        assert len(manifest_hash) == 16
        assert all(c in "0123456789abcdef" for c in manifest_hash)

    def test_schema_columns_match_design(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        emit_curated_manifest(curated_df, manifest_path)
        on_disk = read_parquet(manifest_path)
        assert list(on_disk.columns) == list(MANIFEST_SCHEMA_COLUMNS)

    def test_round_trip_preserves_rows(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        _, expected_hash = emit_curated_manifest(curated_df, manifest_path)
        on_disk = read_parquet(manifest_path)
        # Three input rows -> three output rows.
        assert len(on_disk) == len(curated_df)
        # ``manifest_hash`` is constant across rows in a single file.
        assert on_disk["manifest_hash"].nunique() == 1
        assert on_disk["manifest_hash"].iloc[0] == expected_hash

    def test_sample_id_is_local_namespace(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        emit_curated_manifest(curated_df, manifest_path)
        on_disk = read_parquet(manifest_path)
        # ``sample_id == "local__" + filename without extension``.
        for row in on_disk.itertuples():
            assert row.sample_id.startswith("local__")
            assert row.sample_id == "local__" + Path(row.video_filename).stem

    def test_default_signer_and_source_filled(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        # Input has neither signer_id nor source_dataset; the emitter
        # fills in the defaults from the constants.
        emit_curated_manifest(curated_df, manifest_path)
        on_disk = read_parquet(manifest_path)
        assert (on_disk["signer_id"] == DEFAULT_SIGNER_ID).all()
        assert (on_disk["source_dataset"] == DEFAULT_SOURCE_DATASET).all()

    def test_manifest_version_embedded(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        emit_curated_manifest(curated_df, manifest_path, manifest_version="2.5")
        on_disk = read_parquet(manifest_path)
        assert (on_disk["manifest_version"] == "2.5").all()

    def test_dtypes_match_design_data_models(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        emit_curated_manifest(curated_df, manifest_path)
        on_disk = read_parquet(manifest_path)
        # Per design.md "Data Models" -> "Curated Local Manifest":
        assert on_disk["id"].dtype == "int64"
        assert on_disk["label_class_idx"].dtype == "int32"
        assert on_disk["exists_on_disk"].dtype == "bool"
        assert on_disk["has_special_chars"].dtype == "bool"
        # String columns survive as object dtype on the pandas side.
        for col in ("sample_id", "label", "label_normalized", "region",
                    "video_filename", "video_path", "signer_id",
                    "source_dataset", "manifest_version", "manifest_hash"):
            assert on_disk[col].dtype == object, f"{col} should be object"


# ---------------------------------------------------------------------------
# emit_curated_manifest - hash reproducibility
# ---------------------------------------------------------------------------


class TestManifestHashReproducible:
    def test_same_input_yields_same_hash_across_calls(
        self, curated_df: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        # Two separate emissions to two separate files. The hash must be
        # identical because the inputs are identical.
        out1 = PROJECT_ROOT / "runs" / "_test" / "hash_repro_1.parquet"
        out2 = PROJECT_ROOT / "runs" / "_test" / "hash_repro_2.parquet"
        out1.parent.mkdir(parents=True, exist_ok=True)
        try:
            _, hash1 = emit_curated_manifest(curated_df, out1)
            _, hash2 = emit_curated_manifest(curated_df, out2)
            assert hash1 == hash2
        finally:
            for p in (out1, out2):
                if p.exists():
                    p.unlink()

    def test_hash_invariant_under_input_row_permutation(
        self, curated_df: pd.DataFrame
    ) -> None:
        # Shuffle the input rows; the embedded hash must not change because
        # ``compute_manifest_hash`` sorts by ``sample_id`` before hashing.
        out_a = PROJECT_ROOT / "runs" / "_test" / "hash_perm_a.parquet"
        out_b = PROJECT_ROOT / "runs" / "_test" / "hash_perm_b.parquet"
        out_a.parent.mkdir(parents=True, exist_ok=True)
        try:
            shuffled = curated_df.sample(frac=1, random_state=7).reset_index(drop=True)
            _, hash_orig = emit_curated_manifest(curated_df, out_a)
            _, hash_shuf = emit_curated_manifest(shuffled, out_b)
            assert hash_orig == hash_shuf
        finally:
            for p in (out_a, out_b):
                if p.exists():
                    p.unlink()

    def test_hash_excludes_manifest_hash_column(
        self, curated_df: pd.DataFrame, manifest_path: Path
    ) -> None:
        # Recompute the hash from the on-disk file with the
        # ``manifest_hash`` column dropped; the result must equal the
        # embedded value. This pins the "hash excludes self" contract.
        _, embedded = emit_curated_manifest(curated_df, manifest_path)
        on_disk = read_parquet(manifest_path)
        recomputed = compute_manifest_hash(
            on_disk.drop(columns=["manifest_hash"]),
            sort_by=["sample_id"],
        )
        assert recomputed == embedded

    def test_hash_changes_when_label_changes(
        self, curated_df: pd.DataFrame
    ) -> None:
        # A meaningful change in the data must change the hash.
        out_a = PROJECT_ROOT / "runs" / "_test" / "hash_change_a.parquet"
        out_b = PROJECT_ROOT / "runs" / "_test" / "hash_change_b.parquet"
        out_a.parent.mkdir(parents=True, exist_ok=True)
        try:
            _, hash_a = emit_curated_manifest(curated_df, out_a)
            mutated = curated_df.copy()
            # Edit the first row's label so the normalized value changes.
            mutated.loc[0, "label"] = "khác"
            mutated = add_label_normalized(mutated.drop(columns=["label_normalized"]))
            # Re-derive label_class_idx so the schema check passes; the
            # vocabulary changes by one entry, but the hash test only
            # cares that the resulting bytes differ.
            vocab = build_nam_vocabulary(mutated)
            mutated = assign_label_class_idx(mutated, vocab)
            _, hash_b = emit_curated_manifest(mutated, out_b)
            assert hash_a != hash_b
        finally:
            for p in (out_a, out_b):
                if p.exists():
                    p.unlink()


# ---------------------------------------------------------------------------
# emit_curated_manifest - input handling
# ---------------------------------------------------------------------------


class TestEmitCuratedManifestInputs:
    def test_uses_provided_signer_and_source(
        self, synthetic_video_root: Path, manifest_path: Path
    ) -> None:
        # When the input carries explicit columns the emitter must use
        # them rather than the constant defaults.
        df = pd.DataFrame(
            [
                {
                    "id": 1,
                    "label": "xin chào",
                    "region": "Nam",
                    "video_filename": "D0001N.mp4",
                    "signer_id": "external_signer_42",
                    "source_dataset": "multi_vsl",
                },
            ]
        )
        vocab = build_nam_vocabulary(df)
        df = filter_nam_and_chung_overlap(df, vocab)
        df = assign_label_class_idx(df, vocab)
        df = resolve_video_paths(df, synthetic_video_root)

        emit_curated_manifest(df, manifest_path)
        on_disk = read_parquet(manifest_path)
        assert on_disk["signer_id"].iloc[0] == "external_signer_42"
        assert on_disk["source_dataset"].iloc[0] == "multi_vsl"

    def test_has_special_chars_flag_set_for_question_marks(
        self, synthetic_video_root: Path, manifest_path: Path
    ) -> None:
        df = pd.DataFrame(
            [
                # Plain label - flag stays False.
                {
                    "id": 1,
                    "label": "xin chào",
                    "region": "Nam",
                    "video_filename": "D0001N.mp4",
                },
                # Label containing '?' - flag must flip to True.
                {
                    "id": 2,
                    "label": "ai?",
                    "region": "Nam",
                    "video_filename": "D0002N.mp4",
                },
            ]
        )
        vocab = build_nam_vocabulary(df)
        df = filter_nam_and_chung_overlap(df, vocab)
        df = assign_label_class_idx(df, vocab)
        df = resolve_video_paths(df, synthetic_video_root)

        emit_curated_manifest(df, manifest_path)
        on_disk = read_parquet(manifest_path).sort_values("id")
        assert on_disk["has_special_chars"].tolist() == [False, True]

    def test_rejects_path_outside_project_root(
        self, curated_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        outside = tmp_path / "manifest.parquet"
        with pytest.raises(ValueError, match="escapes project root"):
            emit_curated_manifest(curated_df, outside)

    def test_rejects_when_required_column_missing(
        self, synthetic_video_root: Path, manifest_path: Path
    ) -> None:
        # Missing ``label_class_idx`` -> the schema-conform step inside
        # ``_build_manifest_frame`` raises with a descriptive message.
        df = pd.DataFrame(
            [
                {
                    "id": 1,
                    "label": "xin chào",
                    "region": "Nam",
                    "video_filename": "D0001N.mp4",
                },
            ]
        )
        df = resolve_video_paths(df, synthetic_video_root)
        with pytest.raises(ValueError, match="label_class_idx"):
            emit_curated_manifest(df, manifest_path)


# ---------------------------------------------------------------------------
# assert_class_coverage
# ---------------------------------------------------------------------------


class TestAssertClassCoverage:
    def test_passes_when_every_class_has_resolvable_video(self) -> None:
        df = pd.DataFrame(
            [
                {"label_normalized": "a", "exists_on_disk": True},
                {"label_normalized": "b", "exists_on_disk": True},
            ]
        )
        # No exception expected.
        assert_class_coverage(df, {"a", "b"})

    def test_raises_when_one_class_has_no_resolvable_video(self) -> None:
        df = pd.DataFrame(
            [
                {"label_normalized": "a", "exists_on_disk": True},
                # b is referenced but its video is absent.
                {"label_normalized": "b", "exists_on_disk": False},
            ]
        )
        with pytest.raises(ValueError, match="have no resolvable video"):
            assert_class_coverage(df, {"a", "b"})

    def test_raises_when_class_completely_missing_from_df(self) -> None:
        df = pd.DataFrame(
            [
                {"label_normalized": "a", "exists_on_disk": True},
            ]
        )
        # ``c`` is in the vocabulary but has no row at all -> still a
        # coverage failure, the user must add at least one resolvable row.
        with pytest.raises(ValueError, match="have no resolvable video"):
            assert_class_coverage(df, {"a", "c"})

    def test_error_lists_all_missing_classes(self) -> None:
        df = pd.DataFrame(
            [{"label_normalized": "a", "exists_on_disk": True}]
        )
        vocab = {"a", "b", "c"}
        with pytest.raises(ValueError) as exc_info:
            assert_class_coverage(df, vocab)
        msg = str(exc_info.value)
        # Both missing classes appear in the diagnostic.
        assert "'b'" in msg
        assert "'c'" in msg
        assert "2 of 3" in msg

    def test_passes_when_class_has_at_least_one_resolvable_row(self) -> None:
        # Multiple rows for one class, only one of which resolves -> still
        # passes because the requirement is "at least one" per class.
        df = pd.DataFrame(
            [
                {"label_normalized": "a", "exists_on_disk": True},
                {"label_normalized": "a", "exists_on_disk": False},
                {"label_normalized": "b", "exists_on_disk": True},
            ]
        )
        # No exception.
        assert_class_coverage(df, {"a", "b"})

    def test_raises_when_exists_on_disk_missing(self) -> None:
        df = pd.DataFrame([{"label_normalized": "a"}])
        with pytest.raises(ValueError, match="exists_on_disk"):
            assert_class_coverage(df, {"a"})

    def test_raises_when_label_normalized_missing(self) -> None:
        df = pd.DataFrame([{"label": "a", "exists_on_disk": True}])
        with pytest.raises(ValueError, match="label_normalized"):
            assert_class_coverage(df, {"a"})


# ---------------------------------------------------------------------------
# Integration: emit the real curated manifest from Dataset/label.xlsx
# ---------------------------------------------------------------------------


REAL_XLSX = PROJECT_ROOT / "Dataset" / "label.xlsx"


@pytest.mark.integration
@pytest.mark.skipif(
    not REAL_XLSX.exists() or not DEFAULT_VIDEO_ROOT.is_dir(),
    reason="Dataset/label.xlsx or Dataset/Video/Nam/ not present",
)
class TestRealCuratedManifest:
    """End-to-end: produce ``data/manifests/nam_546_local.parquet``.

    Pins the current local audit-source numbers from Requirement 1 / design
    Component 1:

    * 546 unique classes in the Nam vocabulary.
    * 560 retained rows.
    * 47 local mirror videos currently present under ``Dataset/Video/Nam``.
    * Local class coverage is no longer required here; global trainable
      coverage is enforced by dataset selection on the merged manifest.
    """

    @pytest.fixture(scope="class")
    def curated_real(self) -> pd.DataFrame:
        df = parse_label_xlsx(REAL_XLSX)
        vocab = build_nam_vocabulary(df)
        filtered = filter_nam_and_chung_overlap(df, vocab)
        indexed = assign_label_class_idx(filtered, vocab)
        # Real-world rows do not carry a signer column -> dedup falls back
        # to (label_normalized, video_filename), matching task 2.8 behaviour.
        deduped, _ = deduplicate(indexed)
        return resolve_video_paths(deduped, DEFAULT_VIDEO_ROOT)

    def test_total_retained_is_560(self, curated_real: pd.DataFrame) -> None:
        assert len(curated_real) == 560

    def test_local_manifest_is_audit_only_without_full_class_coverage(
        self, curated_real: pd.DataFrame
    ) -> None:
        vocab = build_nam_vocabulary(curated_real)
        present_labels = set(
            curated_real.loc[
                curated_real["exists_on_disk"].astype(bool), "label_normalized"
            ].unique()
        )
        assert len(present_labels) == 47
        assert len(vocab - present_labels) == 499
        with pytest.raises(ValueError, match="have no resolvable video"):
            assert_class_coverage(curated_real, vocab)

    def test_emit_real_manifest_to_canonical_location(
        self, curated_real: pd.DataFrame
    ) -> None:
        out_path = manifests_dir() / "nam_546_local.parquet"
        # Write to the canonical path so downstream tasks (3.x ingestion,
        # 4.x extraction) pick it up. The file is a real artifact, not a
        # test leftover, so we leave it in place on success.
        written, manifest_hash = emit_curated_manifest(curated_real, out_path)
        assert written.is_file()

        on_disk = read_parquet(written)
        # 560 retained rows, every row carrying the same 16-char hash.
        assert len(on_disk) == 560
        assert int(on_disk["exists_on_disk"].sum()) == 47
        assert int((~on_disk["exists_on_disk"]).sum()) == 513
        assert on_disk["manifest_hash"].nunique() == 1
        assert on_disk["manifest_hash"].iloc[0] == manifest_hash
        # 546 unique classes - the Phase 1 contract.
        assert on_disk["label_normalized"].nunique() == EXPECTED_NAM_VOCAB_SIZE
        # ``label_class_idx`` covers the full [0, 546) range.
        assert on_disk["label_class_idx"].min() == 0
        assert on_disk["label_class_idx"].max() == EXPECTED_NAM_VOCAB_SIZE - 1
        assert on_disk["label_class_idx"].nunique() == EXPECTED_NAM_VOCAB_SIZE
        # Schema columns exactly match the design.
        assert list(on_disk.columns) == list(MANIFEST_SCHEMA_COLUMNS)
