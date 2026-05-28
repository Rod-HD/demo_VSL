import pandas as pd
import pytest

from vsl.ingestion.pipeline import select_trainable_classes


def test_select_trainable_classes_filters_below_threshold_and_reindexes() -> None:
    df = pd.DataFrame(
        [
            {"external_id": "e1", "mapped_label": "b", "label_class_idx": 99},
            {"external_id": "e2", "mapped_label": "b", "label_class_idx": 99},
            {"external_id": "e3", "mapped_label": "a", "label_class_idx": 99},
            {"external_id": "l1", "mapped_label": None, "label_normalized": "c"},
            {"external_id": "l2", "mapped_label": None, "label_normalized": "c"},
            {"external_id": "l3", "mapped_label": None, "label_normalized": "c"},
        ]
    )

    trainable, excluded = select_trainable_classes(df, min_samples_per_class=2)

    assert trainable["label_normalized"].tolist() == ["b", "b", "c", "c", "c"]
    assert trainable["label_class_idx"].tolist() == [0, 0, 1, 1, 1]
    assert excluded.to_dict("records") == [
        {
            "label_normalized": "a",
            "sample_count": 1,
            "min_samples_per_class": 2,
            "excluded_reason": "below_min_samples_per_class",
        }
    ]


def test_select_trainable_classes_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="min_samples_per_class must be >= 1"):
        select_trainable_classes(pd.DataFrame({"mapped_label": ["a"]}), min_samples_per_class=0)
