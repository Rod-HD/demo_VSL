"""Confusion matrix export helpers.

Validates: Requirement 7.3.
Design: Component 8 Evaluation - Confusion matrix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from vsl.common.paths import assert_under_root

__all__ = ["compute_confusion_matrix", "write_confusion_matrix"]


def compute_confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute a true-row, predicted-column confusion matrix."""
    class_labels = np.arange(num_classes)
    return confusion_matrix(labels, preds, labels=class_labels)


def write_confusion_matrix(
    matrix: np.ndarray,
    *,
    csv_path: str | Path,
    png_path: str | Path,
) -> tuple[Path, Path]:
    """Write confusion matrix CSV and log-scale PNG heatmap."""
    csv_target = assert_under_root(csv_path)
    png_target = assert_under_root(png_path)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    png_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix).to_csv(csv_target, index=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(np.log1p(matrix), cmap="viridis")
    ax.set_xlabel("pred")
    ax.set_ylabel("true")
    fig.colorbar(image, ax=ax, label="log1p(count)")
    fig.tight_layout()
    fig.savefig(png_target, dpi=150)
    plt.close(fig)
    return csv_target, png_target
