from __future__ import annotations

import torch

from vsl.models import (
    BiLSTMClassifier,
    BiLSTMConfig,
    STGCNClassifier,
    STGCNConfig,
    TransformerClassifier,
    TransformerConfig,
    adjacency_from_schema,
)


def test_bilstm_forward_smoke() -> None:
    model = BiLSTMClassifier(BiLSTMConfig(k=80, d=3, num_classes=7, d_model=64, hidden_size=32))
    kpts = torch.randn(2, 30, 80, 3)
    lengths = torch.tensor([30, 24], dtype=torch.long)

    logits = model(kpts, lengths)

    assert logits.shape == (2, 7)
    assert model.input_dim == 240
    assert model.mobile_compatible is True


def test_transformer_forward_smoke() -> None:
    model = TransformerClassifier(
        TransformerConfig(
            k=80,
            d=3,
            num_classes=7,
            d_model=64,
            num_layers=2,
            nhead=4,
            dim_feedforward=128,
        )
    )
    kpts = torch.randn(2, 30, 80, 3)
    lengths = torch.tensor([30, 21], dtype=torch.long)

    logits = model(kpts, lengths)

    assert logits.shape == (2, 7)
    assert model.input_dim == 240
    assert model.mobile_compatible is True


def test_stgcn_forward_smoke() -> None:
    model = STGCNClassifier(
        STGCNConfig(
            k=80,
            d=3,
            schema_name="mediapipe_holistic_balanced",
            num_classes=7,
            channels=(8, 8, 16, 16),
        )
    )
    kpts = torch.randn(2, 30, 80, 3)
    lengths = torch.tensor([30, 18], dtype=torch.long)

    logits = model(kpts, lengths)

    assert logits.shape == (2, 7)
    assert model.input_dim == 240
    assert model.mobile_compatible == "conditional"


def test_stgcn_adjacency_is_row_normalized() -> None:
    adjacency = adjacency_from_schema("mmpose_wholebody_minimal", 63)

    assert adjacency.shape == (63, 63)
    assert torch.allclose(adjacency.sum(dim=1), torch.ones(63))
