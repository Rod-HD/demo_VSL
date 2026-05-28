"""Unit tests for ``vsl.ingestion.adapters.base``.

Covers tasks.md task 3.1 (Phase 2 - External Dataset Integration):

* :class:`ExternalAdapter` is an abstract base class - direct
  instantiation must raise ``TypeError``, and a partial subclass that
  fails to implement either ``stage`` or ``iter_samples`` is also
  un-instantiable.
* A concrete subclass that implements both abstract methods works and
  exposes ``name``, ``source_url``, ``access_date``.
* :class:`ExternalSample` and :class:`StagedDataset` carry the design's
  External Merged Manifest fields, including the keypoint-modality
  fields required by Requirement 2.6.

Validates: Requirements 2.1, 2.5, 2.6.
Design: Component 2 External Ingestion Pipeline - Adapters; Data Models -
External Merged Manifest.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pytest

from vsl.ingestion.adapters.base import (
    ExternalAdapter,
    ExternalSample,
    StagedDataset,
)


# ---------------------------------------------------------------------------
# Helpers - minimal concrete adapter for tests
# ---------------------------------------------------------------------------


class _DummyAdapter(ExternalAdapter):
    """Minimal concrete adapter used to verify the ABC contract."""

    name = "dummy"
    source_url = "https://example.invalid/dataset"

    def __init__(self, samples: list[ExternalSample] | None = None) -> None:
        self._samples = samples or []
        self.staged_dirs: list[Path] = []

    def stage(self, dest_dir: Path) -> StagedDataset:
        self.staged_dirs.append(dest_dir)
        self.access_date = "2025-01-15T00:00:00Z"
        return StagedDataset(
            name=self.name,
            path=dest_dir,
            source_url=self.source_url,
            access_date=self.access_date,
            chunk_hashes={"part-0.tar": "deadbeef"},
        )

    def iter_samples(self) -> Iterable[ExternalSample]:
        yield from self._samples


# ---------------------------------------------------------------------------
# ExternalAdapter ABC
# ---------------------------------------------------------------------------


class TestExternalAdapterIsAbstract:
    """``ExternalAdapter`` must not be directly instantiable."""

    def test_direct_instantiation_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            ExternalAdapter()  # type: ignore[abstract]

    def test_subclass_missing_iter_samples_is_abstract(self) -> None:
        class HalfAdapter(ExternalAdapter):
            name = "half"
            source_url = "https://example.invalid"

            def stage(self, dest_dir: Path) -> StagedDataset:  # noqa: D401
                return StagedDataset(
                    name=self.name,
                    path=dest_dir,
                    source_url=self.source_url,
                    access_date="2025-01-15T00:00:00Z",
                )

        with pytest.raises(TypeError):
            HalfAdapter()  # type: ignore[abstract]

    def test_subclass_missing_stage_is_abstract(self) -> None:
        class HalfAdapter(ExternalAdapter):
            name = "half"
            source_url = "https://example.invalid"

            def iter_samples(self) -> Iterable[ExternalSample]:  # noqa: D401
                return iter(())

        with pytest.raises(TypeError):
            HalfAdapter()  # type: ignore[abstract]


class TestExternalAdapterConcreteSubclass:
    """A subclass implementing both abstract methods works end-to-end."""

    def test_default_class_attributes_are_strings(self) -> None:
        # The base class advertises ``name``, ``source_url`` and
        # ``access_date`` as strings; tooling downstream relies on
        # ``isinstance(adapter.source_url, str)`` for manifest writing.
        assert isinstance(ExternalAdapter.name, str)
        assert isinstance(ExternalAdapter.source_url, str)
        assert isinstance(ExternalAdapter.access_date, str)

    def test_concrete_subclass_can_be_instantiated(self) -> None:
        adapter = _DummyAdapter()
        assert isinstance(adapter, ExternalAdapter)
        assert adapter.name == "dummy"
        assert adapter.source_url == "https://example.invalid/dataset"
        # access_date is unset until ``stage`` is called.
        assert adapter.access_date == ""

    def test_stage_records_access_date_and_returns_staged_dataset(
        self, tmp_path: Path
    ) -> None:
        adapter = _DummyAdapter()
        result = adapter.stage(tmp_path / "stage")

        assert isinstance(result, StagedDataset)
        assert result.name == "dummy"
        assert result.path == tmp_path / "stage"
        assert result.source_url == "https://example.invalid/dataset"
        assert result.access_date == "2025-01-15T00:00:00Z"
        assert result.chunk_hashes == {"part-0.tar": "deadbeef"}
        # The adapter records access_date back on itself for the manifest
        # writer (Requirement 2.1).
        assert adapter.access_date == "2025-01-15T00:00:00Z"

    def test_iter_samples_yields_provided_samples(self, tmp_path: Path) -> None:
        sample = ExternalSample(
            external_id="ext-0001",
            original_label="xin chao",
            mapped_label="xin chào",
            signer_id="signer_07",
            modality="video",
            video_path=tmp_path / "videos" / "ext-0001.mp4",
        )
        adapter = _DummyAdapter(samples=[sample])

        out = list(adapter.iter_samples())
        assert out == [sample]


# ---------------------------------------------------------------------------
# ExternalSample dataclass
# ---------------------------------------------------------------------------


class TestExternalSample:
    """Dataclass field shape for the External Merged Manifest contract."""

    def test_video_modality_sample_fields(self, tmp_path: Path) -> None:
        sample = ExternalSample(
            external_id="ext-0001",
            original_label="xin chao",
            mapped_label="xin chào",
            signer_id="signer_07",
            modality="video",
            video_path=tmp_path / "videos" / "ext-0001.mp4",
        )

        assert sample.external_id == "ext-0001"
        assert sample.original_label == "xin chao"
        assert sample.mapped_label == "xin chào"
        assert sample.signer_id == "signer_07"
        assert sample.modality == "video"
        assert sample.video_path == tmp_path / "videos" / "ext-0001.mp4"
        # Optional keypoint fields default to ``None`` for video samples.
        assert sample.keypoint_path is None
        assert sample.keypoint_schema is None
        assert sample.keypoint_dim is None

    def test_keypoint_modality_sample_fields(self, tmp_path: Path) -> None:
        # Requirement 2.6: keypoint-modality samples carry schema + dim.
        sample = ExternalSample(
            external_id="voya-0042",
            original_label="cam on",
            mapped_label="cảm ơn",
            signer_id="voya_signer_03",
            modality="keypoint",
            keypoint_path=tmp_path / "kp" / "voya-0042.npz",
            keypoint_schema="coco_wholebody_133",
            keypoint_dim=2,
        )

        assert sample.modality == "keypoint"
        assert sample.video_path is None
        assert sample.keypoint_path == tmp_path / "kp" / "voya-0042.npz"
        assert sample.keypoint_schema == "coco_wholebody_133"
        assert sample.keypoint_dim == 2

    def test_unmapped_sample_has_none_mapped_label(self) -> None:
        # Requirement 2.3: an external sample whose label maps to nothing
        # in the 546-class vocabulary is excluded downstream; the adapter
        # may signal that with ``mapped_label=None``.
        sample = ExternalSample(
            external_id="ext-9999",
            original_label="not a sign",
            mapped_label=None,
            signer_id="signer_99",
            modality="video",
            video_path=Path("/tmp/x.mp4"),
        )
        assert sample.mapped_label is None

    def test_sample_is_frozen(self, tmp_path: Path) -> None:
        sample = ExternalSample(
            external_id="ext-0001",
            original_label="hi",
            mapped_label="xin chào",
            signer_id="signer_07",
            modality="video",
            video_path=tmp_path / "x.mp4",
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            sample.signer_id = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# StagedDataset dataclass
# ---------------------------------------------------------------------------


class TestStagedDataset:
    """Dataclass field shape for the staging-result contract."""

    def test_required_fields(self, tmp_path: Path) -> None:
        staged = StagedDataset(
            name="multi_vsl",
            path=tmp_path,
            source_url="https://github.com/Etdihatthoc/Multi-VSL",
            access_date="2025-01-15T00:00:00Z",
        )
        assert staged.name == "multi_vsl"
        assert staged.path == tmp_path
        assert staged.source_url == "https://github.com/Etdihatthoc/Multi-VSL"
        assert staged.access_date == "2025-01-15T00:00:00Z"
        # ``chunk_hashes`` defaults to an empty dict for adapters that
        # stage a single archive.
        assert staged.chunk_hashes == {}

    def test_chunk_hashes_round_trip(self, tmp_path: Path) -> None:
        chunks = {"part-0.tar": "abc123", "part-1.tar": "def456"}
        staged = StagedDataset(
            name="vsl400",
            path=tmp_path,
            source_url="https://zenodo.org/records/17943574",
            access_date="2025-01-15T00:00:00Z",
            chunk_hashes=chunks,
        )
        assert staged.chunk_hashes == chunks

    def test_staged_dataset_is_frozen(self, tmp_path: Path) -> None:
        staged = StagedDataset(
            name="multi_vsl",
            path=tmp_path,
            source_url="https://example.invalid",
            access_date="2025-01-15T00:00:00Z",
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            staged.name = "other"  # type: ignore[misc]
