"""Project-root and per-stage path resolver.

Implements the path policy from `requirements.md` Requirement 11.6 and
`design.md` -> "Cross-cutting Concerns - All-on-D-drive, venv-only":

    All generated artifacts (datasets, keypoint caches, checkpoints, logs,
    exports) live under D:/Duy/LVCF/DACD/model/. Nothing the pipeline writes
    may escape this root.

The module exposes:

* ``PROJECT_ROOT`` - a hard-coded resolved ``Path`` to the project root on D.
* ``project_root()`` - accessor returning ``PROJECT_ROOT``.
* ``assert_under_root(p)`` - returns the resolved path if it is contained in
  the project root, otherwise raises ``ValueError``. Use this guard before any
  filesystem write.
* ``manifests_dir`` / ``keypoints_dir(backend)`` / ``augmented_dir(backend)``
  / ``splits_dir`` / ``runs_dir`` / ``reports_dir`` / ``external_dir`` -
  per-stage directory accessors that return paths under ``PROJECT_ROOT`` and
  guarantee the returned path passes ``assert_under_root``.

The accessors do **not** create the directories. That keeps reads cheap and
defers ``mkdir`` to the call site that actually writes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# The project root is hard-coded by Requirement 11.1/11.6: the only legal
# install / artifact root is `D:/Duy/LVCF/DACD/model/`. Resolve once so later
# `Path.is_relative_to` comparisons work even when the caller passes a
# non-canonical path (forward vs back slashes, mixed case on Windows).
PROJECT_ROOT: Final[Path] = Path(r"D:/Duy/LVCF/DACD/model").resolve()


def project_root() -> Path:
    """Return the absolute, resolved project root on the D drive."""
    return PROJECT_ROOT


def assert_under_root(p: Path | str) -> Path:
    """Resolve ``p`` and assert it lies under :data:`PROJECT_ROOT`.

    Returns the resolved ``Path`` on success. Raises ``ValueError`` if the
    resolved path escapes the project root (e.g. via ``..`` traversal, an
    absolute path on the C drive, or a UNC path).

    This is the single guard the pipeline calls before any disk write. It is
    intentionally strict: the pipeline never needs to write outside
    ``PROJECT_ROOT``, so any attempt to do so is a programming error.
    """
    resolved = Path(p).resolve()
    # Path.is_relative_to is the cleanest contains check on 3.9+ and treats
    # the root case correctly (PROJECT_ROOT.is_relative_to(PROJECT_ROOT) is
    # True, which is what we want when a caller passes the root itself).
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(
            f"Path escapes project root: {resolved} is not under {PROJECT_ROOT}"
        )
    return resolved


# -----------------------------------------------------------------------------
# Per-stage directory accessors
# -----------------------------------------------------------------------------
# Mirror the layout from design.md "Architecture - Repository Structure":
#
#   data/manifests/                <- curated + merged Parquet manifests
#   data/keypoints/{backend}/      <- per-sample NPZ + meta JSON
#   data/augmented/{backend}/      <- augmented NPZ + sidecar JSON
#   data/splits/                   <- versioned split Parquet
#   data/reports/                  <- diagnostic CSV / JSON reports
#   runs/                          <- per-experiment run directories
#   external/                      <- staging directories for external datasets


def _data_dir() -> Path:
    return assert_under_root(PROJECT_ROOT / "data")


def manifests_dir() -> Path:
    """``<root>/data/manifests`` — curated and merged Parquet manifests."""
    return assert_under_root(_data_dir() / "manifests")


def keypoints_dir(backend: str) -> Path:
    """``<root>/data/keypoints/{backend}`` — per-sample NPZ outputs.

    ``backend`` must be one of the configured extractor names, typically
    ``"mediapipe"`` or ``"mmpose"``. The value is treated as a single path
    component; a slash, backslash, or ``..`` in the name is rejected so a
    misconfigured backend cannot escape the keypoints root.
    """
    _validate_backend_name(backend)
    return assert_under_root(_data_dir() / "keypoints" / backend)


def augmented_dir(backend: str) -> Path:
    """``<root>/data/augmented/{backend}`` — augmented NPZ outputs."""
    _validate_backend_name(backend)
    return assert_under_root(_data_dir() / "augmented" / backend)


def splits_dir() -> Path:
    """``<root>/data/splits`` — versioned split manifests (Parquet)."""
    return assert_under_root(_data_dir() / "splits")


def reports_dir() -> Path:
    """``<root>/data/reports`` — diagnostic CSV/JSON reports."""
    return assert_under_root(_data_dir() / "reports")


def runs_dir() -> Path:
    """``<root>/runs`` — per-experiment run directories."""
    return assert_under_root(PROJECT_ROOT / "runs")


def external_dir() -> Path:
    """``<root>/external`` — staging for external dataset downloads."""
    return assert_under_root(PROJECT_ROOT / "external")


def _validate_backend_name(backend: str) -> None:
    """Reject backend names that contain path separators or traversal."""
    if not backend or backend in {".", ".."}:
        raise ValueError(f"Invalid backend name: {backend!r}")
    if "/" in backend or "\\" in backend or "\x00" in backend:
        raise ValueError(
            f"Backend name must be a single path component, got {backend!r}"
        )


__all__ = [
    "PROJECT_ROOT",
    "project_root",
    "assert_under_root",
    "manifests_dir",
    "keypoints_dir",
    "augmented_dir",
    "splits_dir",
    "reports_dir",
    "runs_dir",
    "external_dir",
]
