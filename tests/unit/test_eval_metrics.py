from __future__ import annotations

import numpy as np
import pandas as pd

from vsl.common.paths import PROJECT_ROOT
from vsl.eval import (
    aggregate_seed_metrics,
    append_benchmark_row,
    compute_confusion_matrix,
    macro_f1,
    per_class_report,
    top_k_accuracy,
    write_confusion_matrix,
)


def test_metrics_smoke() -> None:
    logits = np.asarray([[5.0, 1.0, 0.0], [0.0, 2.0, 3.0], [1.0, 4.0, 0.0]])
    labels = np.asarray([0, 1, 2])
    preds = logits.argmax(axis=1)

    assert top_k_accuracy(logits, labels, 1) == 1 / 3
    assert top_k_accuracy(logits, labels, 2) == 2 / 3
    assert 0.0 <= macro_f1(preds, labels, 3) <= 1.0
    report = per_class_report(preds, labels, 4)
    assert list(report.columns) == ["class_idx", "precision", "recall", "f1", "support", "zero_support"]
    assert bool(report.loc[3, "zero_support"])


def test_confusion_and_benchmark_writers() -> None:
    matrix = compute_confusion_matrix(np.asarray([0, 1, 1]), np.asarray([0, 1, 2]), 3)
    csv_path, png_path = write_confusion_matrix(
        matrix,
        csv_path=PROJECT_ROOT / "runs" / "_pytest_eval" / "confusion.csv",
        png_path=PROJECT_ROOT / "runs" / "_pytest_eval" / "confusion.png",
    )

    assert csv_path.is_file()
    assert png_path.is_file()
    benchmark_path = append_benchmark_row(
        PROJECT_ROOT / "runs" / "_pytest_eval" / "benchmark.csv",
        {"extractor": "mock", "architecture": "bilstm", "seed": 1, "top1": 0.5},
    )
    df = pd.read_csv(benchmark_path)
    assert df.iloc[-1]["extractor"] == "mock"


def test_multi_seed_aggregation() -> None:
    agg = aggregate_seed_metrics(
        [
            {"top1": 0.5, "top5": 0.7, "macro_f1": 0.4},
            {"top1": 0.7, "top5": 0.9, "macro_f1": 0.6},
        ]
    )

    assert agg["top1"]["mean"] == 0.6
    assert np.isclose(agg["macro_f1"]["std"], 0.1)
