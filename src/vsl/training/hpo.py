"""Optuna hyperparameter-search driver.

Validates: Requirement 6.3.
Design: Component 7 Training - Hyperparameter search.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from vsl.common.paths import assert_under_root

__all__ = ["run_hpo"]


def run_hpo(
    objective: Callable[[object], float],
    *,
    study_name: str,
    storage_path: str | Path,
    history_path: str | Path,
    n_trials: int,
) -> pd.DataFrame:
    """Run an Optuna TPE study and write trial history to CSV."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    import optuna

    storage = assert_under_root(storage_path)
    storage.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{storage.as_posix()}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=n_trials)
    rows = [
        {"number": trial.number, "value": trial.value, "state": str(trial.state), **trial.params}
        for trial in study.trials
    ]
    history = pd.DataFrame(rows)
    target = assert_under_root(history_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(target, index=False)
    return history
