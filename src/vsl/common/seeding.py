"""Centralized seeding for reproducible runs.

Implements the contract from `design.md` -> "Cross-cutting Concerns ->
Reproducibility" and Requirement 11.5:

    `vsl.common.seeding.seed_all(seed)` sets:
      - random.seed(seed)
      - numpy.random.default_rng(seed) AND the legacy global state for
        libraries that still rely on numpy.random.*
      - torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)
      - torch.use_deterministic_algorithms(True) with a config-controlled
        escape hatch for ops without deterministic kernels
      - os.environ["PYTHONHASHSEED"] = str(seed)

The module also caches the freshly created NumPy ``Generator`` so callers can
reuse the same RNG across modules (`from vsl.common.seeding import default_rng`).
"""

from __future__ import annotations

import logging
import os
import random
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# Module-level cache for the canonical NumPy Generator. Populated by
# `seed_all`; readable via `default_rng()`. Tests that re-seed the world will
# observe a refreshed Generator instance.
_DEFAULT_RNG: Optional[np.random.Generator] = None
_LAST_SEED: Optional[int] = None


def seed_all(seed: int, *, deterministic: bool = True) -> None:
    """Seed every supported PRNG and configure deterministic kernels.

    Parameters
    ----------
    seed:
        Non-negative integer used to seed Python's ``random``, NumPy's legacy
        global state plus a fresh ``Generator``, and PyTorch CPU+CUDA RNGs.
    deterministic:
        When ``True`` (default), enable ``torch.use_deterministic_algorithms``
        and ``cudnn.deterministic`` so kernels with deterministic
        implementations are selected. When ``False``, the escape hatch is
        used: kernels without deterministic implementations are allowed,
        which trades exact reproducibility for speed/coverage. The escape
        is exposed because some PyTorch ops have no deterministic kernel
        (see PyTorch docs on use_deterministic_algorithms).

    Notes
    -----
    PyTorch is imported lazily so unit tests that exercise the curation /
    paths modules do not pay the multi-second torch import cost. Importing
    torch eagerly at module-load would also propagate any DLL load issue
    out of every consumer.
    """
    if seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed}")

    global _DEFAULT_RNG, _LAST_SEED

    # PYTHONHASHSEED has to be set in the environment before the interpreter
    # *starts* to influence built-in hash randomization for the current
    # process. We still set it so child processes spawned afterwards (e.g.
    # DataLoader workers, subprocess CLIs) inherit the value, which is what
    # Requirement 11.5 cares about. The current-process hash randomization
    # may already be locked in.
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Standard library
    random.seed(seed)

    # NumPy: seed the legacy global state for libraries that still call
    # `numpy.random.*` directly, and create a fresh `Generator` for new code.
    np.random.seed(seed)
    _DEFAULT_RNG = np.random.default_rng(seed)

    # Torch (CPU + CUDA + cudnn). Imported lazily.
    try:
        import torch
    except ImportError:
        logger.warning("seed_all: torch not importable; skipping torch seeding")
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # cudnn.deterministic + benchmark=False is the historical recipe;
        # use_deterministic_algorithms is the modern global toggle. Set
        # both so older kernels that consult cudnn flags also behave.
        try:
            torch.backends.cudnn.deterministic = bool(deterministic)
            torch.backends.cudnn.benchmark = not deterministic
        except AttributeError:
            # torch built without cudnn (CPU-only wheel)
            pass

        # `use_deterministic_algorithms(True)` requires the env var
        # CUBLAS_WORKSPACE_CONFIG to avoid runtime errors on some CUDA ops.
        # Set the recommended value if the caller has not overridden it.
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

        try:
            torch.use_deterministic_algorithms(deterministic, warn_only=not deterministic)
        except (RuntimeError, AttributeError) as exc:
            # `use_deterministic_algorithms` raises if a non-deterministic
            # op was already invoked earlier in the process. Surface as a
            # warning so the run keeps going; reproducibility is still as
            # good as the seeded RNGs above.
            logger.warning(
                "seed_all: torch.use_deterministic_algorithms(%s) failed: %s",
                deterministic,
                exc,
            )

    _LAST_SEED = seed
    logger.info("seed_all: seeded with %d (deterministic=%s)", seed, deterministic)


def default_rng() -> np.random.Generator:
    """Return the cached ``numpy.random.Generator`` from the last ``seed_all``.

    Raises ``RuntimeError`` if ``seed_all`` has not been called yet, so a
    forgotten seed surfaces as a hard failure rather than a silent
    non-deterministic run.
    """
    if _DEFAULT_RNG is None:
        raise RuntimeError(
            "default_rng() called before seed_all(). Call seed_all(seed) "
            "at the start of every entry point (Requirement 11.5)."
        )
    return _DEFAULT_RNG


def last_seed() -> Optional[int]:
    """Return the seed passed to the most recent ``seed_all`` call, or None."""
    return _LAST_SEED


__all__ = ["seed_all", "default_rng", "last_seed"]
