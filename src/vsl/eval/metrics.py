"""Evaluation metrics for sign classification.

Validates: Requirements 7.1, 7.2, 7.6.
Design: Component 8 Evaluation - Metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

__all__ = ["macro_f1", "per_class_report", "top_k_accuracy"]


def top_k_accuracy(logits: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Compute top-k accuracy for logits and integer labels."""
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    if logits.ndim != 2:
        raise ValueError("logits must have shape (N, C)")
    if labels.shape != (logits.shape[0],):
        raise ValueError("labels must have shape (N,)")
    if k < 1:
        raise ValueError("k must be >= 1")
    k_eff = min(k, logits.shape[1])
    topk = np.argpartition(-logits, kth=k_eff - 1, axis=1)[:, :k_eff]
    return float(np.mean(np.any(topk == labels[:, None], axis=1))) if len(labels) else 0.0


def macro_f1(
    preds: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    *,
    ignore_zero_support: bool = True,
) -> float:
    """Compute macro-F1, optionally excluding classes with zero label support."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    all_labels = np.arange(num_classes)
    if ignore_zero_support:
        supported = np.asarray([idx for idx in all_labels if np.any(labels == idx)])
        if supported.size == 0:
            return 0.0
        return float(f1_score(labels, preds, labels=supported, average="macro", zero_division=0))
    return float(f1_score(labels, preds, labels=all_labels, average="macro", zero_division=0))


def per_class_report(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> pd.DataFrame:
    """Return precision/recall/F1/support for each class."""
    class_labels = np.arange(num_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        preds,
        labels=class_labels,
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "class_idx": class_labels,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(np.int64),
            "zero_support": support == 0,
        }
    )
