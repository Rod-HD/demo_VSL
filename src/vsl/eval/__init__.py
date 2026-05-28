"""Evaluation utilities."""

from vsl.eval.benchmark_table import BENCHMARK_COLUMNS, append_benchmark_row
from vsl.eval.confusion import compute_confusion_matrix, write_confusion_matrix
from vsl.eval.metrics import macro_f1, per_class_report, top_k_accuracy
from vsl.eval.multi_seed import aggregate_seed_metrics, write_multi_seed_metrics

__all__ = [
    "BENCHMARK_COLUMNS",
    "aggregate_seed_metrics",
    "append_benchmark_row",
    "compute_confusion_matrix",
    "macro_f1",
    "per_class_report",
    "top_k_accuracy",
    "write_confusion_matrix",
    "write_multi_seed_metrics",
]
