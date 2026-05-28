"""Multi-seed metric aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from vsl.common.paths import assert_under_root

__all__ = ["aggregate_seed_metrics", "write_multi_seed_metrics"]


def aggregate_seed_metrics(rows: Iterable[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate top1/top5/macro_f1 mean and std over seed rows."""
    items = list(rows)
    result: dict[str, dict[str, float]] = {}
    for key in ("top1", "top5", "macro_f1"):
        values = np.asarray([float(item[key]) for item in items], dtype=np.float64)
        result[key] = {
            "mean": float(values.mean()) if values.size else 0.0,
            "std": float(values.std()) if values.size else 0.0,
        }
    return result


def write_multi_seed_metrics(rows: Iterable[dict[str, float]], path: str | Path) -> Path:
    """Write aggregate metrics JSON."""
    target = assert_under_root(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    items = list(rows)
    payload = {"per_seed": items, "aggregate": aggregate_seed_metrics(items)}
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return target
