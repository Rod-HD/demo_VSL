"""Abstract base for external dataset adapters.

This module defines the contract every external-dataset adapter (Multi-VSL,
VSL400, VOYA_VSL, QIPEDC) must implement, along with the lightweight
dataclasses returned by their ``stage`` and ``iter_samples`` methods.

References:
    * Requirement 2.1 - download/load external datasets and record source URL +
      access date.
    * Requirement 2.5 - merged manifest carries per-sample fields for source
      dataset, original label, mapped label, signer ID, video/keypoint path,
      and modality.
    * Requirement 2.6 - keypoint-modality external samples carry
      ``keypoint_schema`` and ``keypoint_dim``.
    * design.md - Component 2 External Ingestion Pipeline - Adapters.
    * design.md - Data Models - External Merged Manifest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ExternalAdapter",
    "ExternalSample",
    "StagedDataset",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StagedDataset:
    """Result of staging an external dataset to local disk.

    An adapter's ``stage`` method downloads or otherwise materializes an
    external dataset under ``dest_dir`` and returns this record. The
    ``chunk_hashes`` dict maps a relative file/chunk path within the staging
    directory to a content hash (xxhash3_64 or sha256, adapter's choice) so
    that subsequent invocations can detect partial downloads and resume.

    Attributes:
        name: Logical adapter name, e.g. ``"multi_vsl"``, ``"vsl400"``.
        path: Absolute filesystem path to the staging directory.
        source_url: Canonical upstream URL recorded for provenance
            (Requirement 2.1, Data Models - ``source_url``).
        access_date: ISO-8601 timestamp at which the dataset was fetched
            (Requirement 2.1, Data Models - ``access_date``).
        chunk_hashes: Per-chunk content hashes for resumable staging
            (design.md - Component 2, "idempotent and resumable").
    """

    name: str
    path: Path
    source_url: str
    access_date: str
    chunk_hashes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExternalSample:
    """One sample yielded by an adapter's ``iter_samples``.

    The fields mirror the External Merged Manifest columns in design.md
    (Data Models). Either ``video_path`` or ``keypoint_path`` is set
    depending on ``modality``.

    Attributes:
        external_id: Stable identifier within the source dataset. Used to
            build the merged-manifest ``sample_id`` together with the
            adapter ``name``.
        original_label: External dataset's label, before normalization
            (Data Models - ``original_label``).
        mapped_label: Label after NFC + ASCII-lowercase + alias-table
            mapping; one of the 546 Nam-vocabulary labels, or ``None`` when
            the sample is unmapped and will be excluded
            (Requirement 2.2, Requirement 2.3).
        signer_id: Signer identifier within the source dataset.
        video_path: Absolute path to the source video. Required when
            ``modality == "video"``; ``None`` for keypoint-only samples.
        keypoint_path: Absolute path to a precomputed keypoint file.
            Required when ``modality == "keypoint"`` (Requirement 2.6).
        modality: Either ``"video"`` or ``"keypoint"`` (Requirement 2.5).
        keypoint_schema: Schema name for keypoint-modality samples, e.g.
            ``"coco_wholebody_133"`` (Requirement 2.6, Data Models).
        keypoint_dim: Coordinate dimensionality for keypoint-modality
            samples. The merged-manifest schema records ``D`` as
            ``int32`` (design Data Models), so video-stream adapters that
            only know the per-coordinate dimensionality may pass an
            ``int``. Adapters that know both the keypoint count and the
            coordinate dimensionality (for example
            :class:`vsl.ingestion.adapters.voya_vsl.VoyaVslAdapter`,
            which reads ``(T, K, D)`` tensors directly from a Hugging
            Face dataset) may instead pass a ``(K, D)`` tuple so that
            shape validation downstream can use both numbers
            (Requirement 2.6, Data Models).
    """

    external_id: str
    original_label: str
    mapped_label: str | None
    signer_id: str
    modality: str
    video_path: Path | None = None
    keypoint_path: Path | None = None
    keypoint_schema: str | None = None
    keypoint_dim: int | tuple[int, int] | None = None


# ---------------------------------------------------------------------------
# Adapter contract
# ---------------------------------------------------------------------------


class ExternalAdapter(ABC):
    """Abstract base for one external dataset (Multi-VSL, VSL400, ...).

    Concrete subclasses are responsible for two things:

    1. ``stage(dest_dir)`` - idempotently materialize the dataset under
       ``dest_dir`` and return a :class:`StagedDataset` recording the
       provenance (URL, access date, chunk hashes). Re-invocation must be
       safe and resumable (design.md - Component 2, "idempotent and
       resumable").
    2. ``iter_samples()`` - lazily yield :class:`ExternalSample` instances
       for every sample in the staged copy. Mapping to the 546-class Nam
       vocabulary via the alias table is performed downstream
       (Requirement 2.2, 2.3).

    Subclasses must populate ``name``, ``source_url`` and ``access_date``
    before the merged-manifest writer reads them (Requirement 2.1).
    """

    #: Logical adapter name (e.g. ``"multi_vsl"``). Subclasses override
    #: this either as a class attribute or in ``__init__``.
    name: str = ""

    #: Canonical upstream URL recorded for provenance.
    source_url: str = ""

    #: ISO-8601 timestamp at which the dataset was fetched. Set by
    #: ``stage`` when staging completes; may be empty before the first
    #: ``stage`` call.
    access_date: str = ""

    @abstractmethod
    def stage(self, dest_dir: Path) -> StagedDataset:
        """Download or load the dataset into ``dest_dir``.

        Implementations must be idempotent (re-invocation is a no-op when
        the data is already present and hashes match) and resumable
        (partial downloads are detected and continued). On success the
        adapter must set ``self.access_date`` and return a
        :class:`StagedDataset`.

        Args:
            dest_dir: Adapter-specific staging directory under
                ``external/{name}/``. Created if it does not exist.

        Returns:
            A :class:`StagedDataset` describing the staged copy.

        Raises:
            RuntimeError: When all retry attempts fail; a partial-state
                ``staged.json`` is left on disk so a later run can resume
                (design.md - Risks and Mitigations).
        """

    @abstractmethod
    def iter_samples(self) -> Iterable[ExternalSample]:
        """Yield one :class:`ExternalSample` per sample in the staged copy.

        Iteration order is adapter-defined but stable within a single
        invocation. ``mapped_label`` may be left as the original label
        here; the alias-table mapping and unmapped-sample policy are
        applied by the merged-manifest pipeline (Requirement 2.3).

        Yields:
            One :class:`ExternalSample` per sample.
        """
