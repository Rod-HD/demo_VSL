"""Property-based tests for the missing-files report (task 2.7).

Implements **Property 2** from design.md / Correctness Properties:

    For any curated manifest produced from a configured
    ``Dataset/Video/Nam/`` directory, the missing-files report shall list
    exactly those manifest rows whose ``video_path`` does not exist on
    disk.

Validates: Requirement 1.3.
Design: Correctness Properties - Property 2.

Approach
--------
The contract under test is :func:`vsl.curation.pipeline.emit_missing_files_report`,
which is a pure function of the ``exists_on_disk`` column on its input
DataFrame. We therefore drive the property test directly with synthetic
DataFrames that already carry an ``exists_on_disk`` boolean per row,
rather than materializing on-disk video files for each Hypothesis
example. This keeps the test fast (no filesystem round-trip per example
beyond the CSV the function itself writes) while still exercising the
end-to-end "write CSV, read CSV, compare" flow that downstream consumers
rely on.

Three sub-properties together pin the report contract from Requirement 1.3:

* **Report set equality** — the rows in the emitted CSV are exactly the
  input rows whose ``exists_on_disk`` is ``False``.
* **Report subset of input** — every row in the report originates from
  the input (no fabricated rows).
* **Conservation** — ``len(report) + (exists_on_disk == True count)``
  equals the input row count, so the report and the present-rows
  partition the input.
"""

from __future__ import annotations

import itertools
import uuid
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.common.paths import PROJECT_ROOT
from vsl.curation.pipeline import emit_missing_files_report


# ---------------------------------------------------------------------------
# Output directory setup
# ---------------------------------------------------------------------------

# All emitted CSVs land under ``runs/_test/property_2_missing_files/`` so
# they pass :func:`vsl.common.paths.assert_under_root`. We use a unique
# filename per Hypothesis example via a process-wide counter + uuid suffix
# so concurrent shrinking attempts cannot collide on a single path.
_REPORT_DIR: Path = PROJECT_ROOT / "runs" / "_test" / "property_2_missing_files"
_REPORT_DIR.mkdir(parents=True, exist_ok=True)

_counter = itertools.count()


def _next_csv_path() -> Path:
    """Return a unique CSV path under the project root for one example."""
    n = next(_counter)
    # uuid4 keeps the path unique across pytest workers; the counter keeps
    # filenames human-readable when debugging a counterexample.
    return _REPORT_DIR / f"missing_{n:06d}_{uuid.uuid4().hex[:8]}.csv"


@pytest.fixture(scope="module", autouse=True)
def _cleanup_report_dir() -> None:
    """Best-effort cleanup of emitted CSVs after the property tests run."""
    yield
    for csv in _REPORT_DIR.glob("missing_*.csv"):
        try:
            csv.unlink()
        except OSError:
            # Windows may hold a handle briefly; leave the file in that case.
            pass
    try:
        _REPORT_DIR.rmdir()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Strategy: synthetic curated manifests with an exists_on_disk flag
# ---------------------------------------------------------------------------

# Small, finite pools keep counterexamples human-readable. The point of the
# property is the relationship between ``exists_on_disk`` and the emitted
# report, so the surrounding row content (label, region) only needs to vary
# enough to make duplicate-row detection meaningful.
_LABEL_POOL: tuple[str, ...] = (
    "xin chào",
    "cảm ơn",
    "tạm biệt",
    "địa chỉ",
    "đất nước",
)

_REGION_POOL: tuple[str, ...] = ("Nam", "Chung")


@st.composite
def synthetic_curated_manifest(draw: st.DrawFn) -> pd.DataFrame:
    """Generate a curated-manifest-shaped DataFrame with synthetic presence.

    The strategy emits 0-30 rows with the columns the missing-files report
    expects: ``id``, ``label``, ``region``, ``video_filename``, and the
    synthetic ``exists_on_disk`` boolean. ``id`` is unique and
    monotonically increasing so each row has a stable identity that
    survives the CSV round-trip and lets us compare row sets across the
    input and the emitted report.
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
                "exists_on_disk": draw(st.booleans()),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["id", "label", "region", "video_filename", "exists_on_disk"],
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _row_id_set(df: pd.DataFrame) -> set[int]:
    """Return the set of ``id`` values in ``df`` as a Python ``set[int]``.

    Using ``id`` as the row identity is sound because the strategy assigns
    a unique, monotonically increasing ``id`` per row. CSV round-trips
    coerce the column back to ``int64``, so ``int(...)`` keeps the
    comparison type-clean.
    """
    if len(df) == 0:
        return set()
    return {int(x) for x in df["id"].tolist()}


# ---------------------------------------------------------------------------
# Property 2a: Report set equality
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(df=synthetic_curated_manifest())
def test_report_equals_absent_rows(df: pd.DataFrame) -> None:
    """The report rows are exactly the rows where ``exists_on_disk`` is False.

    This is the core set-equality half of Property 2: the missing-files
    report is a *complete* and *sound* enumeration of the absent rows —
    every absent row appears in the report (completeness), and every row
    in the report is absent from disk (soundness). Together with the
    subset and conservation properties below, this pins the report's
    contract end-to-end through the CSV round-trip.

    Validates: Requirement 1.3.
    """
    out_csv = _next_csv_path()
    written = emit_missing_files_report(df, out_csv)

    # Read the report back through the same CSV path callers would.
    report = pd.read_csv(written) if written.stat().st_size > 0 else pd.DataFrame()
    # ``pd.read_csv`` returns an empty DataFrame with no columns when the
    # file is header-only and zero rows; normalise that into a frame with
    # the ``id`` column so the row-id set is always computable.
    if "id" not in report.columns:
        report = pd.DataFrame(columns=["id"])

    expected_absent = df.loc[~df["exists_on_disk"].astype(bool)]
    assert _row_id_set(report) == _row_id_set(expected_absent), (
        f"report set != absent set: "
        f"report={_row_id_set(report)} expected={_row_id_set(expected_absent)}"
    )


# ---------------------------------------------------------------------------
# Property 2b: Report is a subset of the input
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(df=synthetic_curated_manifest())
def test_report_is_subset_of_input(df: pd.DataFrame) -> None:
    """Every row in the report originates from the input.

    The report must never fabricate rows: a row can only land in the
    missing-files report if it was present in the input curated
    manifest. This rules out off-by-one bugs that, for example, append a
    sentinel row or duplicate the last row.

    Validates: Requirement 1.3.
    """
    out_csv = _next_csv_path()
    written = emit_missing_files_report(df, out_csv)

    report = pd.read_csv(written) if written.stat().st_size > 0 else pd.DataFrame()
    if "id" not in report.columns:
        report = pd.DataFrame(columns=["id"])

    assert _row_id_set(report).issubset(_row_id_set(df)), (
        f"report contains ids not in input: "
        f"extra={_row_id_set(report) - _row_id_set(df)}"
    )


# ---------------------------------------------------------------------------
# Property 2c: Conservation — present + report == input
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=100)
@given(df=synthetic_curated_manifest())
def test_report_conservation(df: pd.DataFrame) -> None:
    """``len(report) + (exists_on_disk == True count) == len(input)``.

    The report and the present-rows partition the input row-by-row: no
    row is dropped, no row is duplicated, and no row is silently
    re-classified between present and absent. Combined with the
    set-equality property, this is the structural conservation
    invariant of the missing-files report.

    Validates: Requirement 1.3.
    """
    out_csv = _next_csv_path()
    written = emit_missing_files_report(df, out_csv)

    report = pd.read_csv(written) if written.stat().st_size > 0 else pd.DataFrame()
    n_report = len(report) if "id" in report.columns else 0
    n_present = int(df["exists_on_disk"].astype(bool).sum())

    assert n_report + n_present == len(df), (
        f"conservation violated: report={n_report} present={n_present} "
        f"input={len(df)}"
    )
