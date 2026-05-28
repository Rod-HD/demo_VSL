"""NPZ storage for extracted keypoint sequences.

Validates: Requirements 3.2, 3.3.
Design: Component 3 - Storage, Data Models - Keypoint NPZ Layout.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.extractors.base import KeypointSequence

__all__ = ["KeypointArtifact", "load_keypoint_sequence", "save_keypoint_sequence"]


_SAFE_SAMPLE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


class KeypointArtifact(dict):
    """Serializable paths returned by ``save_keypoint_sequence``."""

    @property
    def npz_path(self) -> Path:
        return Path(self["npz_path"])

    @property
    def metadata_path(self) -> Path:
        return Path(self["metadata_path"])


def save_keypoint_sequence(
    sequence: KeypointSequence,
    *,
    sample_id: str,
    backend: str,
    root: str | Path = PROJECT_ROOT / "data" / "keypoints",
    imputation_fraction: float = 0.0,
    extra_metadata: dict[str, Any] | None = None,
) -> KeypointArtifact:
    """Persist a sequence as ``.npz`` plus ``.meta.json`` sidecar."""
    safe_sample_id = _sanitize_sample_id(sample_id)
    backend_dir = assert_under_root(Path(root) / backend)
    backend_dir.mkdir(parents=True, exist_ok=True)

    npz_path = assert_under_root(backend_dir / f"{safe_sample_id}.npz")
    metadata_path = assert_under_root(backend_dir / f"{safe_sample_id}.meta.json")

    np.savez_compressed(
        npz_path,
        keypoints=sequence.keypoints,
        confidence=sequence.confidence,
        timestamps=sequence.timestamps,
    )

    metadata: dict[str, Any] = {
        "sample_id": sample_id,
        "backend": backend,
        "extractor_name": sequence.extractor_name,
        "extractor_version": sequence.extractor_version,
        "schema_name": sequence.schema_name,
        "schema_dim": list(sequence.schema_dim),
        "frame_count": sequence.frame_count,
        "fps": sequence.fps,
        "source_video": sequence.source_video,
        "imputation_fraction": float(imputation_fraction),
        "npz_path": str(npz_path),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    tmp_path = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(metadata_path)

    return KeypointArtifact(npz_path=str(npz_path), metadata_path=str(metadata_path))


def load_keypoint_sequence(npz_path: str | Path, metadata_path: str | Path) -> KeypointSequence:
    """Load a sequence from NPZ + sidecar metadata."""
    npz_path = assert_under_root(npz_path)
    metadata_path = assert_under_root(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        return KeypointSequence(
            keypoints=data["keypoints"],
            confidence=data["confidence"],
            timestamps=data["timestamps"],
            fps=float(metadata["fps"]),
            source_video=str(metadata["source_video"]),
            extractor_name=str(metadata["extractor_name"]),
            extractor_version=str(metadata["extractor_version"]),
            schema_name=str(metadata["schema_name"]),
        )


def _sanitize_sample_id(sample_id: str) -> str:
    text = sample_id.strip()
    if not text:
        raise ValueError("sample_id must be non-empty")
    return _SAFE_SAMPLE_ID.sub("_", text)
