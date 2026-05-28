"""Unit tests for :class:`vsl.ingestion.adapters.voya_vsl.VoyaVslAdapter`.

Covers tasks.md task 3.5 (Phase 2 - External Dataset Integration):

* :meth:`stage` materializes one NPZ + sidecar per row, records the
  ``keypoint_dim`` derived from the first row, and writes a
  ``staged.json`` containing ``xxh3_64`` chunk hashes per NPZ
  (Requirements 2.1, 2.6).
* :meth:`stage` rejects rows whose keypoint shape does not match the
  first valid row, logging a warning and skipping the row
  (Requirement 2.6).
* :meth:`stage` is idempotent: a second invocation against an
  unchanged staging directory does not re-call the injected
  ``load_dataset`` (design Component 2 - "idempotent and resumable").
* :meth:`iter_samples` yields ``modality="keypoint"`` samples with
  ``mapped_label=None``, the recorded ``keypoint_schema`` /
  ``keypoint_dim``, and a ``keypoint_path`` pointing at an existing
  NPZ file (Requirements 2.5, 2.6).
* :meth:`iter_samples` raises ``RuntimeError`` when called before
  ``stage`` and produces a deterministic order across calls
  (Requirement 5.5).

Validates: Requirements 2.1, 2.5, 2.6.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vsl.ingestion.adapters.base import ExternalSample
from vsl.ingestion.adapters.voya_vsl import (
    KEYPOINTS_SUBDIR,
    STAGED_JSON_NAME,
    VoyaVslAdapter,
)


# ---------------------------------------------------------------------------
# Fakes - in-memory ``datasets`` module
# ---------------------------------------------------------------------------


class _FakeDatasetsModule:
    """Minimal stand-in for the Hugging Face ``datasets`` module.

    The fake implements only the surface area used by
    :meth:`VoyaVslAdapter._materialize_rows`: ``load_dataset`` returns
    the iterable of rows the test set up, and tracks the per-call
    arguments so the idempotency test can assert that the second
    ``stage`` call did not invoke it.
    """

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[dict[str, Any]] = []
        self.disable_progress_calls = 0

    def disable_progress_bars(self) -> None:
        self.disable_progress_calls += 1

    def load_dataset(
        self,
        repo_id: str,
        *,
        split: str,
        cache_dir: str,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {"repo_id": repo_id, "split": split, "cache_dir": cache_dir}
        )
        return list(self.rows)


class _FakeHfApi:
    """Small fake for the Hub file listing used by the VOYA NPZ fallback."""

    def __init__(self, files: list[str]) -> None:
        self.files = files

    def list_repo_files(self, repo_id: str, *, repo_type: str) -> list[str]:
        assert repo_id == "Kateht/VOYA_VSL"
        assert repo_type == "dataset"
        return list(self.files)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_row(
    *,
    sample_id: str,
    label: str,
    signer_id: str,
    t: int = 4,
    k: int = 3,
    d: int = 2,
    seed: int = 0,
    with_confidence: bool = True,
    with_timestamps: bool = True,
) -> dict[str, Any]:
    """Build a single in-memory dataset row with deterministic content."""
    rng = np.random.default_rng(seed)
    keypoints = rng.standard_normal((t, k, d)).astype(np.float32)
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "label": label,
        "signer_id": signer_id,
        "keypoints": keypoints.tolist(),
    }
    if with_confidence:
        row["confidence"] = rng.uniform(0.0, 1.0, size=(t, k)).astype(np.float32).tolist()
    if with_timestamps:
        row["timestamps"] = (np.arange(t) / 30.0).astype(np.float64).tolist()
    return row


@pytest.fixture()
def happy_rows() -> list[dict[str, Any]]:
    """Three well-formed rows of shape ``(T=4, K=3, D=2)``."""
    return [
        _make_row(sample_id="vid_001", label="xin chao", signer_id="signer_a", seed=1),
        _make_row(sample_id="vid_002", label="cam on", signer_id="signer_b", seed=2),
        _make_row(sample_id="vid_003", label="xin chao", signer_id="signer_a", seed=3),
    ]


# ---------------------------------------------------------------------------
# stage() - happy path
# ---------------------------------------------------------------------------


class TestStageHappyPath:
    """End-to-end staging against an injected ``datasets`` module."""

    def test_writes_npz_and_sidecar_per_row(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)

        adapter.stage(tmp_path)

        keypoints_dir = tmp_path / KEYPOINTS_SUBDIR
        npz_files = sorted(p.name for p in keypoints_dir.glob("*.npz"))
        meta_files = sorted(p.name for p in keypoints_dir.glob("*.meta.json"))
        assert npz_files == ["vid_001.npz", "vid_002.npz", "vid_003.npz"]
        assert meta_files == [
            "vid_001.meta.json",
            "vid_002.meta.json",
            "vid_003.meta.json",
        ]

        # Each NPZ should round-trip the source ``(T, K, D)`` tensor and
        # carry the optional confidence + timestamps arrays.
        with np.load(keypoints_dir / "vid_001.npz") as loaded:
            assert loaded["keypoints"].shape == (4, 3, 2)
            assert loaded["confidence"].shape == (4, 3)
            assert loaded["timestamps"].shape == (4,)

    def test_sidecar_records_label_and_signer(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        sidecar = json.loads(
            (tmp_path / KEYPOINTS_SUBDIR / "vid_002.meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert sidecar["label"] == "cam on"
        assert sidecar["signer_id"] == "signer_b"
        assert sidecar["keypoint_schema"] == "voya_vsl_default"
        assert sidecar["keypoint_dim"] == [3, 2]

    def test_staged_json_records_dim_and_xxh3_hashes(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        result = adapter.stage(tmp_path)

        staged_json = json.loads(
            (tmp_path / STAGED_JSON_NAME).read_text(encoding="utf-8")
        )
        assert staged_json["name"] == "voya_vsl"
        assert staged_json["source_url"].endswith("Kateht/VOYA_VSL")
        assert staged_json["repo_id"] == "Kateht/VOYA_VSL"
        assert staged_json["split"] == "train"
        assert staged_json["keypoint_schema"] == "voya_vsl_default"
        assert staged_json["keypoint_dim"] == [3, 2]
        assert staged_json["sample_count"] == 3

        # Every recorded chunk hash must be a 16-character lowercase hex
        # string (xxh3_64 digest length); the keys must be the NPZ
        # basenames so :meth:`stage` can re-validate them in place.
        chunk_hashes = staged_json["chunk_hashes"]
        assert set(chunk_hashes) == {"vid_001.npz", "vid_002.npz", "vid_003.npz"}
        for hex_digest in chunk_hashes.values():
            assert len(hex_digest) == 16
            assert all(c in "0123456789abcdef" for c in hex_digest)

        # The :class:`StagedDataset` returned to the caller mirrors the
        # on-disk record.
        assert result.chunk_hashes == chunk_hashes
        assert result.access_date == staged_json["access_date"]
        assert result.source_url == staged_json["source_url"]

    def test_load_dataset_called_with_self_contained_cache_dir(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        # Requirement 11.6: staging directory must be self-contained on
        # the project's D: drive.
        assert len(fake.calls) == 1
        call = fake.calls[0]
        assert call["repo_id"] == "Kateht/VOYA_VSL"
        assert call["split"] == "train"
        assert Path(call["cache_dir"]) == tmp_path / "hf_cache"

    def test_disables_hf_progress_bars_before_load_dataset(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for key in (
            "HF_DATASETS_DISABLE_PROGRESS_BARS",
            "HF_HUB_DISABLE_PROGRESS_BARS",
            "TQDM_DISABLE",
        ):
            monkeypatch.delenv(key, raising=False)

        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        assert fake.disable_progress_calls == 1
        assert os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] == "1"
        assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
        assert os.environ["TQDM_DISABLE"] == "1"


# ---------------------------------------------------------------------------
# stage() - shape mismatch
# ---------------------------------------------------------------------------


class TestStageRejectsShapeMismatch:
    """Rows whose keypoint tensor does not match the first row are skipped."""

    def test_mismatched_row_is_skipped_and_warning_logged(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        good_a = _make_row(sample_id="row_a", label="xin chao", signer_id="s1", seed=1)
        # Same T but different (K, D) - must be skipped.
        bad_b = _make_row(
            sample_id="row_b",
            label="cam on",
            signer_id="s2",
            t=4,
            k=5,
            d=2,
            seed=2,
        )
        good_c = _make_row(sample_id="row_c", label="cam on", signer_id="s2", seed=3)

        fake = _FakeDatasetsModule(rows=[good_a, bad_b, good_c])
        adapter = VoyaVslAdapter(datasets_module=fake)

        with caplog.at_level(logging.WARNING, logger="vsl.ingestion.adapters.voya_vsl"):
            adapter.stage(tmp_path)

        keypoints_dir = tmp_path / KEYPOINTS_SUBDIR
        staged_npz = sorted(p.name for p in keypoints_dir.glob("*.npz"))
        assert staged_npz == ["row_a.npz", "row_c.npz"]

        staged_json = json.loads(
            (tmp_path / STAGED_JSON_NAME).read_text(encoding="utf-8")
        )
        assert staged_json["sample_count"] == 2
        assert staged_json["keypoint_dim"] == [3, 2]

        # The mismatch must surface in the logs so the operator can
        # audit the source.
        assert any(
            "row_b" in message or "row 1" in message or "shape" in message.lower()
            for message in caplog.messages
        ), caplog.messages

    def test_invalid_keypoints_field_is_skipped(
        self,
        tmp_path: Path,
    ) -> None:
        good = _make_row(sample_id="row_a", label="xin chao", signer_id="s1", seed=1)
        # ``keypoints`` is 2-D rather than 3-D.
        broken: dict[str, Any] = {
            "sample_id": "row_b",
            "label": "cam on",
            "signer_id": "s2",
            "keypoints": [[0.0, 0.0], [0.1, 0.1]],
        }
        fake = _FakeDatasetsModule(rows=[good, broken])
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        keypoints_dir = tmp_path / KEYPOINTS_SUBDIR
        assert sorted(p.name for p in keypoints_dir.glob("*.npz")) == ["row_a.npz"]


# ---------------------------------------------------------------------------
# stage() - idempotency
# ---------------------------------------------------------------------------


class TestStageIsIdempotent:
    """Re-staging an unchanged directory skips the HF download path."""

    def test_second_invocation_skips_load_dataset(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)

        adapter.stage(tmp_path)
        assert len(fake.calls) == 1

        # Second invocation: nothing on disk has changed, so the HF
        # ``load_dataset`` must not be called again.
        result = adapter.stage(tmp_path)
        assert len(fake.calls) == 1
        # The returned ``StagedDataset`` still carries the recorded
        # provenance and chunk hashes.
        assert set(result.chunk_hashes) == {
            "vid_001.npz",
            "vid_002.npz",
            "vid_003.npz",
        }

    def test_corrupted_npz_forces_rematerialization(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)

        adapter.stage(tmp_path)
        assert len(fake.calls) == 1

        # Corrupt one NPZ; the idempotency check must detect the hash
        # mismatch and re-materialize.
        target = tmp_path / KEYPOINTS_SUBDIR / "vid_002.npz"
        target.write_bytes(b"corrupted")

        adapter.stage(tmp_path)
        assert len(fake.calls) == 2


# ---------------------------------------------------------------------------
# stage() - current Hugging Face Merged/*.npz layout
# ---------------------------------------------------------------------------


class TestStageHfMergedNpzFallback:
    """VOYA currently stores samples inside ``Merged/class_*.npz`` files."""

    def test_materializes_sequences_and_labels_from_merged_npz(
        self,
        tmp_path: Path,
    ) -> None:
        source_npz = tmp_path / "source_class_0001.npz"
        sequences = np.asarray(
            [
                np.arange(24, dtype=np.float32).reshape(4, 6),
                np.arange(24, 48, dtype=np.float32).reshape(4, 6),
            ]
        )
        labels = np.asarray([1, 2], dtype=np.int32)
        np.savez(source_npz, sequences=sequences, labels=labels)

        fake_dataset = _FakeDatasetsModule(
            rows=[{"class_0001": "xin chao", "class_0002": "cam on"}]
        )

        def fake_download(
            *,
            repo_id: str,
            filename: str,
            repo_type: str,
            cache_dir: str,
        ) -> str:
            assert repo_id == "Kateht/VOYA_VSL"
            assert filename == "Merged/class_0001.npz"
            assert repo_type == "dataset"
            assert Path(cache_dir) == tmp_path / "hf_cache"
            return str(source_npz)

        adapter = VoyaVslAdapter(
            datasets_module=fake_dataset,
            hf_api_factory=lambda: _FakeHfApi(["Merged/class_0001.npz"]),
            hf_hub_download=fake_download,
        )

        adapter.stage(tmp_path)

        keypoints_dir = tmp_path / KEYPOINTS_SUBDIR
        npz_files = sorted(p.name for p in keypoints_dir.glob("*.npz"))
        assert npz_files == ["class_0001_000000.npz", "class_0001_000001.npz"]

        with np.load(keypoints_dir / "class_0001_000000.npz") as loaded:
            assert loaded["keypoints"].shape == (4, 2, 3)
            assert "confidence" not in loaded.files
            assert "timestamps" not in loaded.files

        sidecar = json.loads(
            (keypoints_dir / "class_0001_000001.meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert sidecar["label"] == "cam on"
        assert sidecar["source_label_id"] == 2
        assert sidecar["keypoint_dim"] == [2, 3]

        samples = list(adapter.iter_samples())
        assert [s.original_label for s in samples] == ["xin chao", "cam on"]
        assert [s.keypoint_dim for s in samples] == [(2, 3), (2, 3)]


# ---------------------------------------------------------------------------
# iter_samples()
# ---------------------------------------------------------------------------


class TestIterSamples:
    """Sample iteration contract for the merged-manifest pipeline."""

    def test_yields_keypoint_modality_samples(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        samples = list(adapter.iter_samples())
        assert len(samples) == 3
        for sample in samples:
            assert isinstance(sample, ExternalSample)
            assert sample.modality == "keypoint"
            assert sample.video_path is None
            assert sample.mapped_label is None
            assert sample.keypoint_schema == "voya_vsl_default"
            assert sample.keypoint_dim == (3, 2)
            assert sample.keypoint_path is not None
            assert sample.keypoint_path.exists()
            assert sample.keypoint_path.suffix == ".npz"
            assert sample.external_id.startswith("voya_vsl/")

    def test_external_id_round_trips_to_npz_filename(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        samples = list(adapter.iter_samples())
        ids = [s.external_id for s in samples]
        assert ids == [
            "voya_vsl/vid_001",
            "voya_vsl/vid_002",
            "voya_vsl/vid_003",
        ]

    def test_label_and_signer_round_trip_from_sidecar(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        samples = list(adapter.iter_samples())
        labels = [(s.original_label, s.signer_id) for s in samples]
        assert labels == [
            ("xin chao", "signer_a"),
            ("cam on", "signer_b"),
            ("xin chao", "signer_a"),
        ]

    def test_iter_samples_before_stage_raises(self) -> None:
        adapter = VoyaVslAdapter(datasets_module=_FakeDatasetsModule(rows=[]))
        with pytest.raises(RuntimeError, match="stage"):
            list(adapter.iter_samples())

    def test_iter_samples_is_deterministic_across_calls(
        self,
        tmp_path: Path,
        happy_rows: list[dict[str, Any]],
    ) -> None:
        fake = _FakeDatasetsModule(rows=happy_rows)
        adapter = VoyaVslAdapter(datasets_module=fake)
        adapter.stage(tmp_path)

        first = [s.external_id for s in adapter.iter_samples()]
        second = [s.external_id for s in adapter.iter_samples()]
        assert first == second
        # Lexicographic order of the NPZ filenames is the staging
        # order recorded in ``staged.json``.
        assert first == sorted(first)
