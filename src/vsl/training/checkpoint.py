"""Run-directory contract for training artifacts.

Validates: Requirements 6.6, 11.5.
Design: Component 7 Training - Run directory contract.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from vsl.common.paths import PROJECT_ROOT, assert_under_root

__all__ = ["RunDirectory", "materialize_run_directory"]


@dataclass(frozen=True, slots=True)
class RunDirectory:
    root: Path
    checkpoints: Path
    tensorboard: Path
    train_log: Path
    run_log: Path


def materialize_run_directory(run_id: str, *, seed: int, config: Any | None = None) -> RunDirectory:
    """Create the standard training run directory and metadata files."""
    root = assert_under_root(PROJECT_ROOT / "runs" / run_id)
    checkpoints = assert_under_root(root / "checkpoints")
    tensorboard = assert_under_root(root / "tb")
    checkpoints.mkdir(parents=True, exist_ok=True)
    tensorboard.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)

    (root / "seed.txt").write_text(f"{int(seed)}\n", encoding="utf-8")
    (root / "git_sha.txt").write_text(_git_sha(), encoding="utf-8")
    (root / "pip_freeze.txt").write_text(_pip_freeze(), encoding="utf-8")
    train_log = root / "train.jsonl"
    train_log.touch(exist_ok=True)
    run_log = root / "run.log"
    run_log.touch(exist_ok=True)
    if config is not None:
        (root / "config.resolved.yaml").write_text(
            OmegaConf.to_yaml(config, resolve=True, sort_keys=False), encoding="utf-8"
        )

    return RunDirectory(
        root=root,
        checkpoints=checkpoints,
        tensorboard=tensorboard,
        train_log=train_log,
        run_log=run_log,
    )


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip() + "\n"
    except Exception:
        return "unknown\n"


def _pip_freeze() -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout
    except Exception:
        return "unavailable\n"
