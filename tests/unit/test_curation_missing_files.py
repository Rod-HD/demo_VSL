"""Unit tests for the missing-files report (task 2.6).

Covers tasks.md task 2.6 (Phase 1 - Curation Pipeline):

* :func:`resolve_video_paths` adds ``video_path`` and ``exists_on_disk``
  columns; ``video_path`` is built from ``Dataset/Video/Nam/{video_filename}``
  and ``exists_on_disk`` reflects on-disk presence.
* :func:`emit_missing_files_report` writes only the rows where
  ``exists_on_disk == False`` to a CSV at the requested path, creating
  parent directories on demand.
* :func:`check_video_presence` returns ``(df_resolved, missing_count)``.
* Integration test against the real ``Dataset/Video/Nam/`` pins the current
  audit-source state: 47 present local mirror videos and 513 missing local
  spreadsheet rows. The missing rows are diagnostics only; trainable coverage
  is decided later from the merged QIPEDC/VSL400 manifest.

Validates: Requirement 1.3.
Design: Component 1 Curation Pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from vsl.common.paths import PROJECT_ROOT
from vsl.curation.label_xlsx_parser import parse_label_xlsx
from vsl.curation.pipeline import (
    DEFAULT_VIDEO_ROOT,
    build_nam_vocabulary,
    check_video_presence,
    emit_missing_files_report,
    filter_nam_and_chung_overlap,
    resolve_video_paths,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures: a temp video root with some files present, some absent
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_video_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a temp directory under the project root with three real videos.

    The fixture creates ``runs/_test/missing_files_<n>/`` so the directory
    passes :func:`vsl.common.paths.assert_under_root`. Three filenames are
    created on disk; the fourth is left absent so the test can verify the
    missing-rows path.
    """
    root = PROJECT_ROOT / "runs" / "_test" / "missing_files_root"
    # Use a unique sub-directory per test run so concurrent tests do not
    # collide. ``mktemp`` returns a Path even though the dir does not exist
    # yet; we create it explicitly below.
    base = tmp_path_factory.mktemp("missing_files_root", numbered=True)
    # ``mktemp`` lives under ``pytest`` cache (``%TEMP%``), which is on the
    # C drive on most Windows machines and would fail
    # ``assert_under_root``. Mirror its name into the project root instead.
    target = root.parent / base.name
    target.mkdir(parents=True, exist_ok=True)
    # Three videos that exist on disk.
    for fname in ("D0001N.mp4", "D0002N.mp4", "D0003N.mp4"):
        (target / fname).write_bytes(b"")
    yield target
    # Best-effort cleanup; ignore if Windows holds a handle.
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
def small_df() -> pd.DataFrame:
    """5-row DataFrame: 3 present, 2 missing (matches synthetic_video_root)."""
    return pd.DataFrame(
        [
            {"id": 1, "label": "a", "region": "Nam", "video_filename": "D0001N.mp4"},
            {"id": 2, "label": "b", "region": "Nam", "video_filename": "D0002N.mp4"},
            {"id": 3, "label": "c", "region": "Nam", "video_filename": "D0003N.mp4"},
            # Chung-overlap that maps to an absent file, mimicking the
            # real-world 13-video deficit.
            {"id": 4, "label": "a", "region": "Chung", "video_filename": "W0042.mp4"},
            # Nam row whose video file is missing.
            {"id": 5, "label": "d", "region": "Nam", "video_filename": "D0156.mp4"},
        ]
    )


# ---------------------------------------------------------------------------
# resolve_video_paths
# ---------------------------------------------------------------------------


class TestResolveVideoPaths:
    def test_adds_video_path_and_exists_on_disk(
        self, small_df: pd.DataFrame, synthetic_video_root: Path
    ) -> None:
        out = resolve_video_paths(small_df, synthetic_video_root)

        assert "video_path" in out.columns
        assert "exists_on_disk" in out.columns
        # The first three are real; the last two are missing.
        assert out["exists_on_disk"].tolist() == [True, True, True, False, False]

        # video_path is the full path joining video_root + filename.
        for row in out.itertuples():
            assert row.video_path == str(synthetic_video_root / row.video_filename)

    def test_does_not_mutate_input(
        self, small_df: pd.DataFrame, synthetic_video_root: Path
    ) -> None:
        before = small_df.copy()
        _ = resolve_video_paths(small_df, synthetic_video_root)
        # Input columns must not have grown.
        pd.testing.assert_frame_equal(small_df, before)

    def test_raises_when_video_filename_column_missing(
        self, synthetic_video_root: Path
    ) -> None:
        df = pd.DataFrame([{"id": 1, "label": "a", "region": "Nam"}])
        with pytest.raises(ValueError, match="video_filename"):
            resolve_video_paths(df, synthetic_video_root)

    def test_raises_when_video_root_escapes_project_root(
        self, small_df: pd.DataFrame
    ) -> None:
        # C:/ is outside the D-drive project root by definition.
        with pytest.raises(ValueError, match="escapes project root"):
            resolve_video_paths(small_df, Path("C:/some/where/else"))

    def test_default_video_root_under_project(self) -> None:
        # The default constant must point at the canonical Nam video root.
        assert DEFAULT_VIDEO_ROOT == (PROJECT_ROOT / "Dataset" / "Video" / "Nam")
        assert DEFAULT_VIDEO_ROOT.is_relative_to(PROJECT_ROOT)


# ---------------------------------------------------------------------------
# emit_missing_files_report
# ---------------------------------------------------------------------------


class TestEmitMissingFilesReport:
    def test_writes_only_missing_rows(
        self,
        small_df: pd.DataFrame,
        synthetic_video_root: Path,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> None:
        # The output CSV must live under the project root or
        # assert_under_root will reject it.
        out_dir = PROJECT_ROOT / "runs" / "_test" / "missing_files_report"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / "missing_files_report.csv"
        try:
            resolved = resolve_video_paths(small_df, synthetic_video_root)
            written = emit_missing_files_report(resolved, out_csv)

            assert written == out_csv.resolve()
            assert written.is_file()

            report = pd.read_csv(written)
            # Two missing rows in the synthetic fixture (ids 4 and 5).
            assert len(report) == 2
            assert sorted(report["id"].tolist()) == [4, 5]
            # Every row in the report has exists_on_disk == False.
            assert (~report["exists_on_disk"].astype(bool)).all()
        finally:
            if out_csv.exists():
                out_csv.unlink()
            try:
                out_dir.rmdir()
            except OSError:
                pass

    def test_writes_header_only_when_no_missing_rows(
        self, synthetic_video_root: Path
    ) -> None:
        # All three rows resolve to present files -> empty report body.
        df = pd.DataFrame(
            [
                {"id": 1, "label": "a", "region": "Nam", "video_filename": "D0001N.mp4"},
                {"id": 2, "label": "b", "region": "Nam", "video_filename": "D0002N.mp4"},
                {"id": 3, "label": "c", "region": "Nam", "video_filename": "D0003N.mp4"},
            ]
        )
        out_dir = PROJECT_ROOT / "runs" / "_test" / "missing_files_report_empty"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / "missing_files_report.csv"
        try:
            resolved = resolve_video_paths(df, synthetic_video_root)
            written = emit_missing_files_report(resolved, out_csv)
            report = pd.read_csv(written)
            assert len(report) == 0
            # Header still present so downstream consumers see a stable schema.
            assert "exists_on_disk" in report.columns
            assert "video_path" in report.columns
        finally:
            if out_csv.exists():
                out_csv.unlink()
            try:
                out_dir.rmdir()
            except OSError:
                pass

    def test_creates_parent_directory_on_demand(
        self, small_df: pd.DataFrame, synthetic_video_root: Path
    ) -> None:
        # The parent directory does not exist yet.
        out_dir = PROJECT_ROOT / "runs" / "_test" / "missing_files_report_nested" / "deep"
        out_csv = out_dir / "missing_files_report.csv"
        # Make sure it really does not exist before the call.
        if out_csv.exists():
            out_csv.unlink()
        if out_dir.exists():
            out_dir.rmdir()
        try:
            resolved = resolve_video_paths(small_df, synthetic_video_root)
            emit_missing_files_report(resolved, out_csv)
            assert out_csv.is_file()
        finally:
            if out_csv.exists():
                out_csv.unlink()
            try:
                out_dir.rmdir()
                out_dir.parent.rmdir()
            except OSError:
                pass

    def test_raises_when_exists_on_disk_missing(self) -> None:
        df = pd.DataFrame([{"id": 1, "video_filename": "x.mp4"}])
        with pytest.raises(ValueError, match="exists_on_disk"):
            emit_missing_files_report(
                df,
                PROJECT_ROOT / "runs" / "_test" / "should_not_be_written.csv",
            )

    def test_raises_when_path_escapes_project_root(
        self, small_df: pd.DataFrame, synthetic_video_root: Path
    ) -> None:
        resolved = resolve_video_paths(small_df, synthetic_video_root)
        with pytest.raises(ValueError, match="escapes project root"):
            emit_missing_files_report(resolved, Path("C:/escape/missing.csv"))


# ---------------------------------------------------------------------------
# check_video_presence (helper)
# ---------------------------------------------------------------------------


class TestCheckVideoPresence:
    def test_returns_dataframe_and_missing_count(
        self, small_df: pd.DataFrame, synthetic_video_root: Path
    ) -> None:
        df, missing_count = check_video_presence(small_df, synthetic_video_root)
        assert missing_count == 2
        assert "exists_on_disk" in df.columns
        assert int((~df["exists_on_disk"]).sum()) == missing_count

    def test_zero_missing_when_all_present(
        self, synthetic_video_root: Path
    ) -> None:
        df = pd.DataFrame(
            [
                {"id": 1, "label": "a", "region": "Nam", "video_filename": "D0001N.mp4"},
                {"id": 2, "label": "b", "region": "Nam", "video_filename": "D0002N.mp4"},
            ]
        )
        _, missing_count = check_video_presence(df, synthetic_video_root)
        assert missing_count == 0


# ---------------------------------------------------------------------------
# Integration: real Dataset/Video/Nam/ + real label.xlsx
# ---------------------------------------------------------------------------


REAL_XLSX = PROJECT_ROOT / "Dataset" / "label.xlsx"


@pytest.mark.integration
@pytest.mark.skipif(
    not REAL_XLSX.exists() or not DEFAULT_VIDEO_ROOT.is_dir(),
    reason="Dataset/label.xlsx or Dataset/Video/Nam/ not present",
)
class TestRealMissingFilesReport:
    """Pin the current local audit-source counts.

    ``Dataset/Video/Nam`` currently contains the 47 local videos mirrored from
    QIPEDC. The full spreadsheet still retains 560 local-audit rows, so the
    missing-files report now records 513 absent rows. This is expected after
    the project switched trainable selection to the merged all-source manifest.
    """

    @pytest.fixture(scope="class")
    def curated_resolved(self) -> pd.DataFrame:
        df = parse_label_xlsx(REAL_XLSX)
        vocab = build_nam_vocabulary(df)
        filtered = filter_nam_and_chung_overlap(df, vocab)
        return resolve_video_paths(filtered, DEFAULT_VIDEO_ROOT)

    def test_present_count_is_47(self, curated_resolved: pd.DataFrame) -> None:
        n_present = int(curated_resolved["exists_on_disk"].sum())
        assert n_present == 47

    def test_missing_count_is_513(self, curated_resolved: pd.DataFrame) -> None:
        n_missing = int((~curated_resolved["exists_on_disk"]).sum())
        assert n_missing == 513

    def test_total_retained_is_560(self, curated_resolved: pd.DataFrame) -> None:
        assert len(curated_resolved) == 560

    def test_missing_rows_match_current_local_audit_state(
        self, curated_resolved: pd.DataFrame
    ) -> None:
        missing = curated_resolved.loc[~curated_resolved["exists_on_disk"]]
        # The current local mirror keeps 47 Nam videos on disk; the remaining
        # 500 Nam rows plus 13 Chung-overlap rows are absent from this local
        # audit source and are covered by external trainable sources later.
        assert missing["region"].value_counts().to_dict() == {"Nam": 500, "Chung": 13}

    def test_emits_real_report(self, curated_resolved: pd.DataFrame) -> None:
        out_path = PROJECT_ROOT / "data" / "reports" / "missing_files_report.csv"
        try:
            written = emit_missing_files_report(curated_resolved, out_path)
            assert written.is_file()
            report = pd.read_csv(written)
            assert len(report) == 513
        finally:
            # Leave the file in place; downstream tasks (2.9 manifest
            # emitter) read it. This is a real artifact, not a test
            # leftover, so do not delete on cleanup.
            pass
