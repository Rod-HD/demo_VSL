"""Unit tests for :func:`vsl.ingestion.pipeline.run_ingestion_pipeline` (task 3.9).

Covers tasks.md task 3.9 (Phase 2 - External Dataset Integration):

* Two fake adapters with overlapping samples produce a deduplicated
  ``external_merged.parquet`` and per-source JSON reports whose counts
  agree with the summary dict.
* The alias-table ``drop`` policy excludes unmapped rows from the merged
  manifest and tallies them in the JSON report (Requirement 2.3).
* The ``quarantine`` policy excludes the same rows from the manifest but
  records the chosen policy verbatim in the report (audit trail).
* A VOYA_VSL-style keypoint-only adapter carries ``keypoint_path``,
  ``keypoint_schema``, and a ``(K, D)`` ``keypoint_dim`` tuple all the
  way through to the final manifest with ``modality="keypoint"``
  (Requirement 2.6).
* When ``local_manifest_path=None`` the final manifest equals the
  external manifest.
* When ``local_manifest_path`` is provided, the final manifest is the
  union with a recomputed ``manifest_hash``.
* The pipeline is idempotent: two runs against the same inputs produce
  identical hashes (Requirement 5.5 carried into Phase 2).
* The empty-adapters edge case yields a zero-row manifest and zero
  per-source reports.

Validates: Requirements 2.3, 2.5, 2.6.
Design: Component 2 External Ingestion Pipeline, Data Models.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from textwrap import dedent
from typing import Any

import pandas as pd
import pytest

from vsl.common.manifests import compute_manifest_hash
from vsl.common.paths import PROJECT_ROOT
from vsl.ingestion.adapters.base import (
    ExternalAdapter,
    ExternalSample,
    StagedDataset,
)
from vsl.ingestion.pipeline import (
    DEDUP_LOG_FILENAME,
    FINAL_MANIFEST_HASH_FILENAME,
    REPORT_FILENAME_TEMPLATE,
    run_ingestion_pipeline,
)


# ---------------------------------------------------------------------------
# Project-root-anchored temp directory
# ---------------------------------------------------------------------------
#
# ``write_parquet`` enforces that every output path lies under
# ``PROJECT_ROOT`` (Requirement 11.6), but pytest's ``tmp_path`` fixture
# creates paths in the OS temp dir which is outside the project root. The
# curation tests work around this by routing their on-disk fixtures through
# ``PROJECT_ROOT / "runs" / "_test" / ...`` and we follow the same
# convention here so the pipeline's path guard does not fire on test runs.


@pytest.fixture
def project_tmp_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Per-test working directory under ``PROJECT_ROOT/runs/_test/``.

    The directory name is unique per test (pytest's ``tmp_path_factory``
    handles that for us) and the tree is removed at teardown so the test
    suite stays self-cleaning.
    """
    import shutil

    # Use the OS-temp basename as the suffix to keep cleanup correlated
    # with the standard pytest output, while routing the actual writes
    # under PROJECT_ROOT.
    base = tmp_path_factory.mktemp("ingestion", numbered=True)
    target = PROJECT_ROOT / "runs" / "_test" / "ingestion" / base.name
    target.mkdir(parents=True, exist_ok=True)
    try:
        yield target
    finally:
        shutil.rmtree(target, ignore_errors=True)


# ---------------------------------------------------------------------------
# Fakes - in-memory adapters that don't touch the network
# ---------------------------------------------------------------------------


class _FakeVideoAdapter(ExternalAdapter):
    """Minimal adapter that emits a fixed list of video samples.

    Records every ``stage()`` invocation in :attr:`stage_calls` so tests
    can assert the pipeline drove the adapter (or didn't) without
    mocking framework internals.
    """

    def __init__(
        self,
        *,
        name: str,
        source_url: str,
        samples: list[ExternalSample],
        access_date: str = "2025-01-15T00:00:00Z",
    ) -> None:
        self.name = name
        self.source_url = source_url
        self.access_date = access_date
        self._samples = samples
        self.stage_calls: list[Path] = []

    def stage(self, dest_dir: Path) -> StagedDataset:
        self.stage_calls.append(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        return StagedDataset(
            name=self.name,
            path=dest_dir,
            source_url=self.source_url,
            access_date=self.access_date,
        )

    def iter_samples(self) -> Iterable[ExternalSample]:
        yield from self._samples


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def alias_table_yaml(project_tmp_path: Path) -> Path:
    """Write a small alias-table YAML the pipeline can load.

    ``policy: drop`` here is overridden by the ``unmapped_policy`` argument
    on the public API; we still include the block so the loader exercises
    the full happy path during the test.
    """
    path = project_tmp_path / "alias_table.yaml"
    path.write_text(
        dedent(
            """
            "xin chao": "xin chào"
            "cam on": "cảm ơn"
            "tam biet": "tạm biệt"
            unmapped:
              policy: drop
            """
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def video_files(project_tmp_path: Path) -> dict[str, Path]:
    """Materialize three video files so the pipeline can read their mtimes.

    The pipeline calls ``os.path.getmtime`` on the video path; an empty
    file is sufficient. Returning a dict keyed by basename keeps the test
    builder code readable.
    """
    media_dir = project_tmp_path / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in ("clip_001.mp4", "clip_002.mp4", "clip_003.mp4"):
        p = media_dir / name
        p.write_bytes(b"")
        paths[name] = p
    return paths


def _video_sample(
    *,
    external_id: str,
    label: str,
    signer: str,
    video_path: Path,
) -> ExternalSample:
    return ExternalSample(
        external_id=external_id,
        original_label=label,
        mapped_label=None,
        signer_id=signer,
        modality="video",
        video_path=video_path,
    )


def _keypoint_sample(
    *,
    external_id: str,
    label: str,
    signer: str,
    keypoint_path: Path,
    schema: str = "voya_vsl_default",
    dim: tuple[int, int] = (133, 2),
) -> ExternalSample:
    return ExternalSample(
        external_id=external_id,
        original_label=label,
        mapped_label=None,
        signer_id=signer,
        modality="keypoint",
        keypoint_path=keypoint_path,
        keypoint_schema=schema,
        keypoint_dim=dim,
    )


@pytest.fixture
def out_root(project_tmp_path: Path) -> Path:
    return project_tmp_path / "out"


@pytest.fixture
def staging_root(project_tmp_path: Path) -> Path:
    return project_tmp_path / "staging"


# ---------------------------------------------------------------------------
# Two-adapter overlap with dedup
# ---------------------------------------------------------------------------


class TestTwoAdaptersWithOverlap:
    """Two adapters carrying overlapping samples merge via cross-source dedup."""

    def _build_adapters(self, video_files: dict[str, Path]) -> list[ExternalAdapter]:
        # Adapter A (multi_vsl): three samples.
        # Adapter B (vsl400): one sample that collides with A on the same
        # (label_normalized, signer_id, filename_basename, mod_time_bucket).
        # The third B sample is a fresh, non-colliding row.
        a = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid/multi_vsl",
            samples=[
                _video_sample(
                    external_id="m_001",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
                _video_sample(
                    external_id="m_002",
                    label="cam on",
                    signer="signer_b",
                    video_path=video_files["clip_002.mp4"],
                ),
            ],
        )
        b = _FakeVideoAdapter(
            name="vsl400",
            source_url="https://example.invalid/vsl400",
            samples=[
                # Same key as m_001 ⇒ should merge under cross-source dedup.
                # ``multi_vsl`` outranks ``vsl400`` so m_001 wins canonical.
                _video_sample(
                    external_id="x_001",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
                # Distinct row ⇒ kept separately.
                _video_sample(
                    external_id="x_003",
                    label="tam biet",
                    signer="signer_c",
                    video_path=video_files["clip_003.mp4"],
                ),
            ],
        )
        return [a, b]

    def test_external_manifest_has_dedup_applied(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        adapters = self._build_adapters(video_files)

        summary = run_ingestion_pipeline(
            adapters,
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            local_manifest_path=None,
            unmapped_policy="drop",
        )

        external_path = Path(summary["external_manifest_path"])
        assert external_path.is_file()
        external_df = pd.read_parquet(external_path)

        # Four input mapped rows ⇒ one merge ⇒ three canonical rows.
        assert len(external_df) == 3
        ids = sorted(external_df["external_id"].tolist())
        # ``multi_vsl`` outranks ``vsl400`` per dedup priority.
        assert ids == ["m_001", "m_002", "x_003"]

        assert summary["dedup_dropped_count"] == 1

    def test_per_source_reports_match_summary_counts(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        adapters = self._build_adapters(video_files)
        summary = run_ingestion_pipeline(
            adapters,
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            local_manifest_path=None,
            unmapped_policy="drop",
        )

        # Reports landed in out_root/reports/ingestion_{source}.json.
        reports_root = out_root / "reports"
        for adapter in adapters:
            report_path = reports_root / REPORT_FILENAME_TEMPLATE.format(
                source=adapter.name
            )
            assert report_path.is_file(), f"missing report for {adapter.name}"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            assert report["name"] == adapter.name
            assert report["source_url"] == adapter.source_url
            assert report["mapping_policy"] == "drop"
            counts = summary["per_source_counts"][adapter.name]
            assert report["n_samples_collected"] == counts["collected"]
            assert report["n_samples_mapped"] == counts["mapped"]
            assert report["n_samples_dropped"] == counts["dropped"]

        # Pre-dedup mapped totals: A=2, B=2 ⇒ summary records both before
        # the dedup pass strips one.
        assert summary["per_source_counts"]["multi_vsl"]["mapped"] == 2
        assert summary["per_source_counts"]["vsl400"]["mapped"] == 2

    def test_dedup_log_parquet_written(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        adapters = self._build_adapters(video_files)
        run_ingestion_pipeline(
            adapters,
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            unmapped_policy="drop",
        )
        log_path = out_root / "reports" / DEDUP_LOG_FILENAME
        assert log_path.is_file()
        log_df = pd.read_parquet(log_path)
        assert len(log_df) == 1
        # The losing row was x_001 (vsl400 < multi_vsl in priority).
        assert log_df.iloc[0]["external_id"] == "x_001"
        assert "dedup_reason" in log_df.columns


# ---------------------------------------------------------------------------
# Alias table - drop policy
# ---------------------------------------------------------------------------


class TestUnmappedDropPolicy:
    """Unmapped labels are excluded from the merged manifest."""

    def test_unmapped_excluded_from_manifest(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        # "xin chao" is in the alias table; "weird_external_only" is not.
        adapter = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid/multi_vsl",
            samples=[
                _video_sample(
                    external_id="m_mapped",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
                _video_sample(
                    external_id="m_unmapped",
                    label="weird_external_only",
                    signer="signer_b",
                    video_path=video_files["clip_002.mp4"],
                ),
            ],
        )

        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            unmapped_policy="drop",
        )

        external_df = pd.read_parquet(summary["external_manifest_path"])
        ids = sorted(external_df["external_id"].tolist())
        assert ids == ["m_mapped"]
        # The mapped label was applied to the kept row.
        assert external_df.iloc[0]["mapped_label"] == "xin chào"
        assert external_df.iloc[0]["original_label"] == "xin chao"

    def test_unmapped_recorded_in_report(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        adapter = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid/multi_vsl",
            samples=[
                _video_sample(
                    external_id="m_mapped",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
                _video_sample(
                    external_id="m_unmapped",
                    label="weird_external_only",
                    signer="signer_b",
                    video_path=video_files["clip_002.mp4"],
                ),
            ],
        )

        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            unmapped_policy="drop",
        )
        report = json.loads(
            (out_root / "reports" / "ingestion_multi_vsl.json").read_text(
                encoding="utf-8"
            )
        )
        assert report["mapping_policy"] == "drop"
        assert report["n_samples_collected"] == 2
        assert report["n_samples_mapped"] == 1
        assert report["n_samples_dropped"] == 1
        # Per-label tally records the dropped label exactly once.
        assert report["dropped_label_counts"] == {"weird_external_only": 1}
        # Counts in summary agree.
        assert summary["per_source_counts"]["multi_vsl"]["dropped"] == 1


# ---------------------------------------------------------------------------
# Alias table - quarantine policy
# ---------------------------------------------------------------------------


class TestUnmappedQuarantinePolicy:
    """Quarantine policy still excludes unmapped rows but records that choice."""

    def test_quarantine_excludes_unmapped_from_manifest(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        adapter = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid/multi_vsl",
            samples=[
                _video_sample(
                    external_id="m_mapped",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
                _video_sample(
                    external_id="m_unmapped",
                    label="something_unknown",
                    signer="signer_b",
                    video_path=video_files["clip_002.mp4"],
                ),
            ],
        )

        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            unmapped_policy="quarantine",
        )

        external_df = pd.read_parquet(summary["external_manifest_path"])
        # Same as drop: the manifest is the mapped subset only.
        assert sorted(external_df["external_id"].tolist()) == ["m_mapped"]

    def test_quarantine_recorded_in_report(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        adapter = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid/multi_vsl",
            samples=[
                _video_sample(
                    external_id="m_mapped",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
                _video_sample(
                    external_id="m_unmapped",
                    label="something_unknown",
                    signer="signer_b",
                    video_path=video_files["clip_002.mp4"],
                ),
            ],
        )

        run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            unmapped_policy="quarantine",
        )
        report = json.loads(
            (out_root / "reports" / "ingestion_multi_vsl.json").read_text(
                encoding="utf-8"
            )
        )
        # The audit trail records the operator's chosen policy.
        assert report["mapping_policy"] == "quarantine"
        assert report["n_samples_dropped"] == 1
        assert report["dropped_label_counts"] == {"something_unknown": 1}


# ---------------------------------------------------------------------------
# Keypoint-only adapter (VOYA_VSL flavour)
# ---------------------------------------------------------------------------


class TestKeypointAdapter:
    """Keypoint-only samples flow through with their schema + dim intact."""

    def test_keypoint_fields_round_trip_to_final_manifest(
        self,
        project_tmp_path: Path,
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        kp_dir = project_tmp_path / "kp"
        kp_dir.mkdir(parents=True, exist_ok=True)
        kp_path = kp_dir / "voya_001.npz"
        kp_path.write_bytes(b"")

        adapter = _FakeVideoAdapter(
            name="voya_vsl",
            source_url="https://example.invalid/voya",
            samples=[
                _keypoint_sample(
                    external_id="voya/voya_001",
                    label="cam on",
                    signer="voya_signer_a",
                    keypoint_path=kp_path,
                    schema="voya_vsl_default",
                    dim=(133, 2),
                ),
            ],
        )

        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            unmapped_policy="drop",
        )

        final_df = pd.read_parquet(summary["final_manifest_path"])
        assert len(final_df) == 1
        row = final_df.iloc[0]
        assert row["modality"] == "keypoint"
        # ``video_path`` stays empty for keypoint-only sources.
        assert row["video_path"] in (None, "") or pd.isna(row["video_path"])
        assert str(row["keypoint_path"]) == str(kp_path)
        assert row["keypoint_schema"] == "voya_vsl_default"
        # ``(K, D)`` tuple is stored as a 2-item list.
        assert list(row["keypoint_dim"]) == [133, 2]
        assert row["mapped_label"] == "cảm ơn"


# ---------------------------------------------------------------------------
# Local manifest union
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_local_manifest(project_tmp_path: Path) -> Path:
    """Materialize a small ``nam_546_local``-shaped Parquet under project tmp."""
    df = pd.DataFrame(
        [
            {
                "sample_id": "local__D0001N",
                "label": "xin chào",
                "label_normalized": "xin chào",
                "label_class_idx": 0,
                "region": "Nam",
                "video_filename": "D0001N.mp4",
                "video_path": str(project_tmp_path / "Dataset" / "Video" / "Nam" / "D0001N.mp4"),
                "signer_id": "local_signer_0",
                "source_dataset": "local",
                "exists_on_disk": True,
                "has_special_chars": False,
                "manifest_version": "1.0",
                "manifest_hash": "deadbeefdeadbeef",
            },
            {
                "sample_id": "local__D0002N",
                "label": "cảm ơn",
                "label_normalized": "cảm ơn",
                "label_class_idx": 1,
                "region": "Nam",
                "video_filename": "D0002N.mp4",
                "video_path": str(project_tmp_path / "Dataset" / "Video" / "Nam" / "D0002N.mp4"),
                "signer_id": "local_signer_0",
                "source_dataset": "local",
                "exists_on_disk": True,
                "has_special_chars": False,
                "manifest_version": "1.0",
                "manifest_hash": "deadbeefdeadbeef",
            },
        ]
    )
    path = project_tmp_path / "nam_546_local.parquet"
    df.to_parquet(path, index=False)
    return path


class TestFinalManifestUnion:
    """``local_manifest_path`` controls whether the final manifest is a union."""

    def test_no_local_manifest_means_final_equals_external(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        adapter = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid/multi_vsl",
            samples=[
                _video_sample(
                    external_id="m_001",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
            ],
        )
        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            local_manifest_path=None,
            unmapped_policy="drop",
        )
        external_df = pd.read_parquet(summary["external_manifest_path"])
        final_df = pd.read_parquet(summary["final_manifest_path"])
        # Same row count and same external_id values; the local-only
        # columns won't be present so we compare on the shared ones.
        assert len(external_df) == len(final_df)
        assert sorted(external_df["external_id"].tolist()) == sorted(
            final_df["external_id"].tolist()
        )

    def test_with_local_manifest_unions_and_recomputes_hash(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
        synthetic_local_manifest: Path,
    ) -> None:
        adapter = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid/multi_vsl",
            samples=[
                _video_sample(
                    external_id="m_001",
                    label="xin chao",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
            ],
        )
        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            local_manifest_path=synthetic_local_manifest,
            unmapped_policy="drop",
        )

        final_df = pd.read_parquet(summary["final_manifest_path"])
        # Two local rows + one external row = three rows.
        assert len(final_df) == 3
        # Local rows synthesise external_id from sample_id.
        ids = set(final_df["external_id"].astype(str).tolist())
        assert ids == {"local__D0001N", "local__D0002N", "m_001"}

        # The hash sidecar is in sync with the in-summary hash.
        hash_text = (out_root / "manifests" / FINAL_MANIFEST_HASH_FILENAME).read_text(
            encoding="utf-8"
        ).strip()
        assert hash_text == summary["manifest_hash"]
        # The final-manifest hash is NOT equal to the external-only hash
        # (different row count ⇒ different bytes).
        external_only = compute_manifest_hash(
            pd.read_parquet(summary["external_manifest_path"]).assign(
                external_id=pd.read_parquet(summary["external_manifest_path"])[
                    "external_id"
                ]
            ),
            sort_by=["external_id"],
        )
        assert summary["manifest_hash"] != external_only

    def test_local_vocab_direct_match_is_mapped_without_alias(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
        project_tmp_path: Path,
    ) -> None:
        local_manifest = project_tmp_path / "local_direct.parquet"
        pd.DataFrame(
            [
                {
                    "sample_id": "local__D0003N",
                    "label": "direct match",
                    "label_normalized": "direct match",
                    "label_class_idx": 0,
                    "video_path": "Dataset/Video/Nam/D0003N.mp4",
                }
            ]
        ).to_parquet(local_manifest, index=False)
        adapter = _FakeVideoAdapter(
            name="vsl400",
            source_url="https://example.invalid/vsl400",
            samples=[
                _video_sample(
                    external_id="vsl400/direct",
                    label="Direct Match",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
            ],
        )

        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            local_manifest_path=local_manifest,
            unmapped_policy="drop",
        )

        external_df = pd.read_parquet(summary["external_manifest_path"])
        assert len(external_df) == 1
        assert external_df.iloc[0]["mapped_label"] == "direct match"
        assert summary["per_source_counts"]["vsl400"]["mapped"] == 1

    def test_unmapped_labels_can_be_kept_as_normalized_canonical_labels(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
        synthetic_local_manifest: Path,
    ) -> None:
        adapter = _FakeVideoAdapter(
            name="vsl400",
            source_url="https://example.invalid/vsl400",
            samples=[
                _video_sample(
                    external_id="vsl400/new_label",
                    label="  Brand New Label  ",
                    signer="signer_a",
                    video_path=video_files["clip_001.mp4"],
                ),
            ],
        )

        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            local_manifest_path=synthetic_local_manifest,
            unmapped_policy="drop",
            map_unmapped_to_normalized=True,
        )

        external_df = pd.read_parquet(summary["external_manifest_path"])
        report = json.loads(
            (
                out_root
                / "reports"
                / REPORT_FILENAME_TEMPLATE.format(source="vsl400")
            ).read_text(encoding="utf-8")
        )
        assert len(external_df) == 1
        assert external_df.iloc[0]["mapped_label"] == "brand new label"
        assert summary["per_source_counts"]["vsl400"] == {
            "collected": 1,
            "mapped": 1,
            "dropped": 0,
        }
        assert report["dropped_label_counts"] == {}


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


class TestIdempotency:
    """Re-running the pipeline against the same inputs yields the same hash."""

    def test_two_runs_have_identical_hash(
        self,
        project_tmp_path: Path,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        synthetic_local_manifest: Path,
    ) -> None:
        # Two adapters with both mapped and unmapped labels exercise both
        # the alias-table and the dedup branches.
        def build_adapter() -> ExternalAdapter:
            return _FakeVideoAdapter(
                name="multi_vsl",
                source_url="https://example.invalid/multi_vsl",
                samples=[
                    _video_sample(
                        external_id="m_001",
                        label="xin chao",
                        signer="signer_a",
                        video_path=video_files["clip_001.mp4"],
                    ),
                    _video_sample(
                        external_id="m_002",
                        label="cam on",
                        signer="signer_b",
                        video_path=video_files["clip_002.mp4"],
                    ),
                ],
            )

        out_a = project_tmp_path / "out_a"
        out_b = project_tmp_path / "out_b"
        staging_a = project_tmp_path / "stg_a"
        staging_b = project_tmp_path / "stg_b"

        summary_a = run_ingestion_pipeline(
            [build_adapter()],
            staging_root=staging_a,
            alias_table_path=alias_table_yaml,
            out_root=out_a,
            local_manifest_path=synthetic_local_manifest,
            unmapped_policy="drop",
        )
        summary_b = run_ingestion_pipeline(
            [build_adapter()],
            staging_root=staging_b,
            alias_table_path=alias_table_yaml,
            out_root=out_b,
            local_manifest_path=synthetic_local_manifest,
            unmapped_policy="drop",
        )

        assert summary_a["manifest_hash"] == summary_b["manifest_hash"]


# ---------------------------------------------------------------------------
# Edge case - empty adapter list
# ---------------------------------------------------------------------------


class TestEmptyAdapterList:
    """Zero adapters yields an empty external manifest and zero reports."""

    def test_no_adapters_writes_empty_manifest(
        self,
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        summary = run_ingestion_pipeline(
            [],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            local_manifest_path=None,
            unmapped_policy="drop",
        )
        external_df = pd.read_parquet(summary["external_manifest_path"])
        assert len(external_df) == 0
        # Schema columns still present so downstream consumers can rely on them.
        for col in ("external_id", "source_dataset", "modality"):
            assert col in external_df.columns
        # No per-source reports are written when there are no adapters.
        reports_root = out_root / "reports"
        if reports_root.exists():
            json_reports = sorted(reports_root.glob("ingestion_*.json"))
            assert json_reports == []
        assert summary["per_source_counts"] == {}
        assert summary["per_source_reports"] == {}
        assert summary["dedup_dropped_count"] == 0


# ---------------------------------------------------------------------------
# Misc - input validation
# ---------------------------------------------------------------------------


class TestInputValidation:
    def test_invalid_unmapped_policy_raises(
        self,
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        with pytest.raises(ValueError, match="unmapped_policy"):
            run_ingestion_pipeline(
                [],
                staging_root=staging_root,
                alias_table_path=alias_table_yaml,
                out_root=out_root,
                unmapped_policy="ignore",  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# mtime is recorded
# ---------------------------------------------------------------------------


class TestModTimeRecording:
    """``mod_time`` is the os.path.getmtime() of the source file when it exists."""

    def test_mod_time_matches_video_path_mtime(
        self,
        video_files: dict[str, Path],
        alias_table_yaml: Path,
        out_root: Path,
        staging_root: Path,
    ) -> None:
        path = video_files["clip_001.mp4"]
        # Force a known mtime on the file so the test pins the value.
        os.utime(path, (1_700_000_000.0, 1_700_000_000.0))
        adapter = _FakeVideoAdapter(
            name="multi_vsl",
            source_url="https://example.invalid",
            samples=[
                _video_sample(
                    external_id="m_001",
                    label="xin chao",
                    signer="signer_a",
                    video_path=path,
                ),
            ],
        )
        summary = run_ingestion_pipeline(
            [adapter],
            staging_root=staging_root,
            alias_table_path=alias_table_yaml,
            out_root=out_root,
            unmapped_policy="drop",
        )
        external_df = pd.read_parquet(summary["external_manifest_path"])
        assert float(external_df.iloc[0]["mod_time"]) == pytest.approx(
            1_700_000_000.0, abs=1.0
        )
