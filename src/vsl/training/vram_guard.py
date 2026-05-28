"""VRAM/OOM retry ladder for training steps.

Validates: Requirement 6.4.
Design: Component 7 Training - VRAM guard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

from vsl.common.paths import assert_under_root

__all__ = ["VRAMGuardResult", "is_oom_error", "run_with_oom_retry"]

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class VRAMGuardResult:
    value: object
    batch_size: int
    activation_checkpointing: bool
    retries: int


def is_oom_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text or "cublas_status_alloc_failed" in text


def run_with_oom_retry(
    fn: Callable[[int, bool], T],
    *,
    batch_size: int,
    profiling_path: str | Path,
) -> VRAMGuardResult:
    """Run ``fn(batch_size, checkpointing)`` with one OOM retry ladder."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    attempts = [(batch_size, False), (max(1, batch_size // 2), True)]
    last_exc: BaseException | None = None
    for retry_idx, (candidate_batch, checkpointing) in enumerate(attempts):
        try:
            value = fn(candidate_batch, checkpointing)
            return VRAMGuardResult(value, candidate_batch, checkpointing, retry_idx)
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
            last_exc = exc

    target = assert_under_root(profiling_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "failed": True,
                "reason": "oom_after_retry",
                "initial_batch_size": int(batch_size),
                "last_error": str(last_exc),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    raise RuntimeError(f"OOM after retry ladder; wrote profiling diagnostics to {target}") from last_exc
