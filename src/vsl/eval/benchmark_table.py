"""Atomic benchmark table appender."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from vsl.common.paths import assert_under_root

__all__ = ["BENCHMARK_COLUMNS", "append_benchmark_row"]


BENCHMARK_COLUMNS = [
    "extractor",
    "architecture",
    "seed",
    "top1",
    "top5",
    "macro_f1",
    "params",
    "vram_peak_gb",
    "mobile_compatible",
    "cpu_latency_ms",
    "git_sha",
    "run_id",
]


def append_benchmark_row(path: str | Path, row: dict[str, Any]) -> Path:
    """Append one row to benchmark CSV via tmp+replace."""
    target = assert_under_root(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    normalized = {column: row.get(column) for column in BENCHMARK_COLUMNS}
    if target.exists():
        df = pd.read_csv(target)
        df = pd.concat([df, pd.DataFrame([normalized])], ignore_index=True)
    else:
        df = pd.DataFrame([normalized], columns=BENCHMARK_COLUMNS)
    tmp = target.with_suffix(target.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(target)
    return target
