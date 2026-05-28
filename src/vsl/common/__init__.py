"""Shared cross-cutting utilities for the `vsl` pipeline.

This package collects the reproducibility, configuration, logging, manifest,
and path helpers that every later phase relies on. See
`design.md` -> "Cross-cutting Concerns" for the contracts.

Submodules
----------
* :mod:`vsl.common.paths`     - project-root resolver and per-stage directories
* :mod:`vsl.common.seeding`   - ``seed_all`` for Python/NumPy/PyTorch
* :mod:`vsl.common.logging`   - ``setup`` for rich console + JSON-line file log
* :mod:`vsl.common.config`    - ``load_run`` / ``dump_resolved`` for OmegaConf+Pydantic
* :mod:`vsl.common.manifests` - Parquet I/O and ``compute_manifest_hash``
"""

from __future__ import annotations

from . import config, logging, manifests, paths, seeding

__all__ = ["config", "logging", "manifests", "paths", "seeding"]
