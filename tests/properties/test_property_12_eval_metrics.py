from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from vsl.eval import aggregate_seed_metrics, compute_confusion_matrix, macro_f1, per_class_report, top_k_accuracy


@given(
    n=st.integers(min_value=1, max_value=30),
    c=st.integers(min_value=2, max_value=8),
)
@settings(max_examples=100)
def test_evaluation_metrics_match_reference(n: int, c: int) -> None:
    rng = np.random.default_rng(n * 100 + c)
    logits = rng.normal(size=(n, c)).astype(np.float32)
    labels = rng.integers(0, c, size=n, dtype=np.int64)
    preds = logits.argmax(axis=1)

    assert top_k_accuracy(logits, labels, 1) == float(np.mean(preds == labels))
    supported = np.asarray([idx for idx in range(c) if np.any(labels == idx)])
    assert np.isclose(
        macro_f1(preds, labels, c),
        f1_score(labels, preds, labels=supported, average="macro", zero_division=0),
    )
    report = per_class_report(preds, labels, c)
    p, r, f, s = precision_recall_fscore_support(labels, preds, labels=np.arange(c), zero_division=0)
    assert np.allclose(report["precision"], p)
    assert np.allclose(report["recall"], r)
    assert np.allclose(report["f1"], f)
    assert np.array_equal(report["support"].to_numpy(), s)
    assert np.array_equal(
        compute_confusion_matrix(preds, labels, c),
        confusion_matrix(labels, preds, labels=np.arange(c)),
    )


def test_multi_seed_aggregate_matches_numpy() -> None:
    rows = [
        {"top1": 0.1, "top5": 0.4, "macro_f1": 0.2},
        {"top1": 0.3, "top5": 0.8, "macro_f1": 0.6},
    ]
    agg = aggregate_seed_metrics(rows)
    assert agg["top1"]["mean"] == float(np.mean([0.1, 0.3]))
    assert agg["top5"]["std"] == float(np.std([0.4, 0.8]))
