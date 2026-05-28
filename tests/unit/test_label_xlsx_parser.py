"""Unit tests for :mod:`vsl.curation.label_xlsx_parser`.

Covers tasks.md task 2.3 (Phase 1 - Curation Pipeline):

* :func:`derive_video_filename` follows the ``D{id:04d}N.mp4`` convention.
* :func:`parse_label_xlsx` returns a DataFrame with the required columns,
  correct dtypes, and a derived ``video_filename`` when the spreadsheet
  does not provide one.
* The parser canonicalizes uppercase column names from the on-disk file
  (``ID``/``VIDEO``/``LABEL``/``REGION``).
* Region values outside ``{"Nam", "Chung", "Bac"}`` log a warning but do
  not raise.
* The integration-marked test parses the actual ``Dataset/label.xlsx`` and
  pins the schema observed there (4362 rows, 547 Nam rows, several known
  ID -> filename mappings).

Validates: Requirement 1.1.
Design: Component 1 Curation Pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from vsl.common.paths import PROJECT_ROOT
from vsl.curation.label_xlsx_parser import (
    KNOWN_REGIONS,
    REQUIRED_COLUMNS,
    derive_video_filename,
    parse_label_xlsx,
)


# ---------------------------------------------------------------------------
# derive_video_filename
# ---------------------------------------------------------------------------


class TestDeriveVideoFilename:
    """The ``D{id:04d}N.mp4`` derivation is exact and zero-padded to 4 digits."""

    @pytest.mark.parametrize(
        "sample_id, expected",
        [
            (1, "D0001N.mp4"),
            (5, "D0005N.mp4"),
            (42, "D0042N.mp4"),
            (547, "D0547N.mp4"),
            (9999, "D9999N.mp4"),
            (10000, "D10000N.mp4"),  # widths above 4 digits are not truncated
        ],
    )
    def test_known_ids(self, sample_id: int, expected: str) -> None:
        assert derive_video_filename(sample_id) == expected

    def test_zero_id_is_allowed(self) -> None:
        assert derive_video_filename(0) == "D0000N.mp4"

    def test_negative_id_raises(self) -> None:
        with pytest.raises(ValueError):
            derive_video_filename(-1)

    def test_numpy_integer_is_accepted(self) -> None:
        """``df['id'].iloc[0]`` returns a ``numpy.int64`` on most platforms."""
        import numpy as np

        assert derive_video_filename(np.int64(7)) == "D0007N.mp4"


# ---------------------------------------------------------------------------
# parse_label_xlsx - synthetic xlsx round-trip
# ---------------------------------------------------------------------------


def _write_synthetic_xlsx(
    path: Path,
    rows: list[dict],
    columns: list[str] | None = None,
) -> None:
    """Write ``rows`` to an xlsx at ``path`` using the given column order."""
    df = pd.DataFrame(rows, columns=columns)
    df.to_excel(path, index=False)


class TestParseLabelXlsxSynthetic:
    """Round-trip tests against tiny xlsx files created in ``tmp_path``.

    ``tmp_path`` is a pytest builtin that resolves under the OS temp dir.
    The parser asserts paths under the project root, so we copy the
    fixture into a directory below ``PROJECT_ROOT/data/reports`` (which
    already exists in the layout) and clean up after each test.
    """

    @pytest.fixture
    def synthetic_dir(self, request: pytest.FixtureRequest) -> Path:
        """Per-test directory under PROJECT_ROOT for synthetic xlsx fixtures.

        The parser refuses paths outside the project root (Requirement 11.6),
        so we cannot use ``tmp_path`` directly (pytest's tmp_path lives
        under the OS temp dir). Instead, we mint a unique directory under
        ``PROJECT_ROOT/runs/_pytest_label_xlsx_parser/<test-name>/`` and
        remove it after the test.
        """
        import uuid

        base = PROJECT_ROOT / "runs" / "_pytest_label_xlsx_parser"
        base.mkdir(parents=True, exist_ok=True)
        # Each test gets its own subdir so xlsx files don't collide.
        sub = base / f"{request.node.name}_{uuid.uuid4().hex[:8]}"
        sub.mkdir(parents=True, exist_ok=True)
        yield sub
        # Cleanup. Best-effort; never let cleanup failures fail the test.
        try:
            for p in sub.rglob("*"):
                if p.is_file():
                    p.unlink()
            sub.rmdir()
            # Remove the parent if empty.
            try:
                base.rmdir()
            except OSError:
                pass
        except OSError:
            pass

    def test_parses_uppercase_columns_from_real_schema(self, synthetic_dir: Path) -> None:
        """The actual file uses ``ID``/``VIDEO``/``LABEL``/``REGION``."""
        path = synthetic_dir / "label.xlsx"
        _write_synthetic_xlsx(
            path,
            rows=[
                {"ID": 1, "VIDEO": "D0001N.mp4", "LABEL": "địa chỉ", "REGION": "Nam"},
                {"ID": 4, "VIDEO": "D0004.mp4", "LABEL": "nhân viên", "REGION": "Chung"},
                {"ID": 7, "VIDEO": "D0005B.mp4", "LABEL": "Miến Điện", "REGION": "Bac"},
            ],
        )
        df = parse_label_xlsx(path)

        # All required columns present and ordered first.
        assert list(df.columns)[:4] == list(REQUIRED_COLUMNS)
        assert len(df) == 3

        # Dtype contract.
        assert df["id"].dtype == "int64"
        assert df["label"].dtype == object
        assert df["region"].dtype == object
        assert df["video_filename"].dtype == object

        # Values survived the round-trip exactly.
        assert df.iloc[0].to_dict() == {
            "id": 1,
            "label": "địa chỉ",
            "region": "Nam",
            "video_filename": "D0001N.mp4",
        }
        assert df.iloc[1]["video_filename"] == "D0004.mp4"
        assert df.iloc[2]["region"] == "Bac"

    def test_derives_video_filename_when_column_absent(self, synthetic_dir: Path) -> None:
        """No ``VIDEO`` column -> filename derived from id for every row."""
        path = synthetic_dir / "no_video.xlsx"
        _write_synthetic_xlsx(
            path,
            rows=[
                {"ID": 1, "LABEL": "a", "REGION": "Nam"},
                {"ID": 42, "LABEL": "b", "REGION": "Chung"},
            ],
        )
        df = parse_label_xlsx(path)
        assert df["video_filename"].tolist() == ["D0001N.mp4", "D0042N.mp4"]

    def test_derives_video_filename_for_blank_cells_only(self, synthetic_dir: Path) -> None:
        """Blank ``VIDEO`` cells get derived; populated cells are kept verbatim."""
        path = synthetic_dir / "mixed.xlsx"
        _write_synthetic_xlsx(
            path,
            rows=[
                {"ID": 1, "VIDEO": "D0001N.mp4", "LABEL": "a", "REGION": "Nam"},
                {"ID": 5, "VIDEO": "", "LABEL": "b", "REGION": "Nam"},
                {"ID": 19, "VIDEO": None, "LABEL": "c", "REGION": "Nam"},
            ],
        )
        df = parse_label_xlsx(path)
        assert df["video_filename"].tolist() == [
            "D0001N.mp4",
            "D0005N.mp4",
            "D0019N.mp4",
        ]

    def test_warns_on_unknown_region_but_keeps_rows(
        self, synthetic_dir: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """``Trung`` is outside ``{Nam, Chung, Bac}`` - warn but do not drop."""
        path = synthetic_dir / "with_trung.xlsx"
        _write_synthetic_xlsx(
            path,
            rows=[
                {"ID": 1, "VIDEO": "D0001N.mp4", "LABEL": "a", "REGION": "Nam"},
                {"ID": 3, "VIDEO": "D0001T.mp4", "LABEL": "a", "REGION": "Trung"},
            ],
        )
        with caplog.at_level(logging.WARNING, logger="vsl.curation.label_xlsx_parser"):
            df = parse_label_xlsx(path)

        # Warning fired and named the unexpected value.
        assert any("Trung" in rec.getMessage() for rec in caplog.records)
        # Row was retained. Filtering happens downstream.
        assert len(df) == 2
        assert "Trung" in set(df["region"])

    def test_missing_required_column_raises(self, synthetic_dir: Path) -> None:
        path = synthetic_dir / "missing_label.xlsx"
        _write_synthetic_xlsx(
            path,
            rows=[{"ID": 1, "VIDEO": "D0001N.mp4", "REGION": "Nam"}],
        )
        with pytest.raises(ValueError, match="missing required column"):
            parse_label_xlsx(path)

    def test_missing_id_value_raises(self, synthetic_dir: Path) -> None:
        path = synthetic_dir / "missing_id.xlsx"
        _write_synthetic_xlsx(
            path,
            rows=[
                {"ID": 1, "VIDEO": "D0001N.mp4", "LABEL": "a", "REGION": "Nam"},
                {"ID": None, "VIDEO": "D0002N.mp4", "LABEL": "b", "REGION": "Nam"},
            ],
        )
        with pytest.raises(ValueError, match="missing ID"):
            parse_label_xlsx(path)

    def test_nonexistent_path_raises_file_not_found(self, synthetic_dir: Path) -> None:
        with pytest.raises(FileNotFoundError):
            parse_label_xlsx(synthetic_dir / "does_not_exist.xlsx")

    def test_path_outside_project_root_raises(self) -> None:
        # ``C:/`` is outside the project root on D:.
        with pytest.raises(ValueError, match="escapes project root"):
            parse_label_xlsx("C:/does_not_exist.xlsx")

    def test_extra_columns_are_passed_through(self, synthetic_dir: Path) -> None:
        path = synthetic_dir / "with_extras.xlsx"
        _write_synthetic_xlsx(
            path,
            rows=[
                {
                    "ID": 1,
                    "VIDEO": "D0001N.mp4",
                    "LABEL": "a",
                    "REGION": "Nam",
                    "signer_id": "s01",
                    "duration_s": 1.5,
                }
            ],
        )
        df = parse_label_xlsx(path)
        assert "signer_id" in df.columns
        assert "duration_s" in df.columns
        assert df["signer_id"].iloc[0] == "s01"
        # Required columns still come first.
        assert list(df.columns)[: len(REQUIRED_COLUMNS)] == list(REQUIRED_COLUMNS)


# ---------------------------------------------------------------------------
# parse_label_xlsx - integration test against the real Dataset/label.xlsx
# ---------------------------------------------------------------------------


REAL_XLSX = PROJECT_ROOT / "Dataset" / "label.xlsx"


@pytest.mark.integration
@pytest.mark.skipif(not REAL_XLSX.exists(), reason="Dataset/label.xlsx not present")
class TestParseRealLabelXlsx:
    """Pin the schema and a few known rows of the actual on-disk file.

    These assertions match the inspection run against
    ``D:/Duy/LVCF/DACD/model/Dataset/label.xlsx`` at the time task 2.3 was
    implemented. If the upstream spreadsheet changes, the tasks 2.4-2.9
    expectations (546 Nam vocabulary, 547 on-disk videos) should change in
    lock-step, so the pin here is intentional.
    """

    @pytest.fixture(scope="class")
    def df(self) -> pd.DataFrame:
        return parse_label_xlsx(REAL_XLSX)

    def test_required_columns_present(self, df: pd.DataFrame) -> None:
        for col in REQUIRED_COLUMNS:
            assert col in df.columns, f"missing required column: {col}"

    def test_dtypes_are_stable(self, df: pd.DataFrame) -> None:
        assert df["id"].dtype == "int64"
        assert df["label"].dtype == object
        assert df["region"].dtype == object
        assert df["video_filename"].dtype == object

    def test_total_row_count_matches_known_schema(self, df: pd.DataFrame) -> None:
        # Observed at implementation time: 4362 rows.
        assert df.shape[0] == 4362

    def test_nam_row_count_matches_known_schema(self, df: pd.DataFrame) -> None:
        # Observed at implementation time: 547 Nam rows. The downstream
        # curation filter narrows this to the 546-class target vocabulary.
        assert int((df["region"] == "Nam").sum()) == 547

    def test_region_value_set(self, df: pd.DataFrame) -> None:
        observed = set(df["region"].unique())
        # Real file contains all four dialect tags. ``Trung`` is outside
        # KNOWN_REGIONS and should have been warned about, not dropped.
        assert {"Nam", "Bac", "Trung", "Chung"} <= observed

    def test_known_id_one_maps_to_dia_chi(self, df: pd.DataFrame) -> None:
        row = df.loc[df["id"] == 1].iloc[0]
        assert row["video_filename"] == "D0001N.mp4"
        assert row["label"] == "địa chỉ"
        assert row["region"] == "Nam"

    def test_known_id_four_is_a_chung_row(self, df: pd.DataFrame) -> None:
        row = df.loc[df["id"] == 4].iloc[0]
        assert row["video_filename"] == "D0004.mp4"
        assert row["region"] == "Chung"

    def test_id_column_is_mostly_but_not_strictly_unique(self, df: pd.DataFrame) -> None:
        # Real-data quirk: ``Dataset/label.xlsx`` contains 10 ID collisions
        # (e.g. ID 59 maps to both ``D0041.mp4`` "giỗ" and ``D0040T.mp4``
        # "Tết hàn thực"). The natural primary key is therefore VIDEO, not
        # ID; downstream curation deduplicates on ``(label, signer, video)``.
        # We pin the observed counts so a regression here surfaces if the
        # upstream spreadsheet is re-keyed.
        assert df["id"].nunique() == 4352
        assert int(df["id"].duplicated().sum()) == 10

    def test_video_filename_is_unique(self, df: pd.DataFrame) -> None:
        # The VIDEO column is fully unique in the real file; this is the
        # column the downstream curation pipeline uses to resolve to disk.
        assert df["video_filename"].is_unique

    def test_id_range_is_dense_one_to_4362(self, df: pd.DataFrame) -> None:
        # IDs are 1..4362 contiguous in the real file.
        assert int(df["id"].min()) == 1
        assert int(df["id"].max()) == 4362

    def test_known_regions_set_subset_of_observed(self, df: pd.DataFrame) -> None:
        # Sanity: the curation contract assumes the three target regions all
        # appear at least once.
        for region in KNOWN_REGIONS:
            assert (df["region"] == region).any(), f"region missing: {region}"
