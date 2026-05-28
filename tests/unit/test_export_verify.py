from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
from torch import nn

from vsl.common.paths import PROJECT_ROOT
from vsl.export.to_onnx import OnnxExportConfig, export_to_onnx
from vsl.export.verify import OnnxVerificationConfig, verify_onnx_equivalence


class LengthAwareModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_classes = 3
        self.linear = nn.Linear(4, 3)

    def forward(self, keypoints: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pooled = keypoints.flatten(start_dim=2).sum(dim=1) / lengths.to(keypoints.dtype)[:, None]
        return self.linear(pooled)


def test_verify_onnx_equivalence_passes_for_matching_model() -> None:
    output_dir = PROJECT_ROOT / "runs" / "_unit_export_verify" / "exports"
    if output_dir.parent.exists():
        shutil.rmtree(output_dir.parent)
    model = LengthAwareModel()
    exported = export_to_onnx(
        model,
        OnnxExportConfig(
            run_id="unit_verify",
            output_dir=output_dir,
            target_frames=5,
            k=2,
            d=2,
            num_classes=3,
        ),
    )
    keypoints = torch.randn(2, 5, 2, 2)
    lengths = torch.tensor([5, 3], dtype=torch.long)

    result = verify_onnx_equivalence(
        model,
        OnnxVerificationConfig(onnx_path=exported.onnx_path, atol=1e-5),
        keypoints=keypoints,
        lengths=lengths,
    )

    assert result.passed is True
    assert result.max_abs_error <= 1e-5
    assert result.torch_output_shape == [2, 3]
    assert result.onnx_output_shape == [2, 3]


def test_verify_onnx_equivalence_raises_on_mismatch() -> None:
    output_dir = PROJECT_ROOT / "runs" / "_unit_export_verify_mismatch" / "exports"
    if output_dir.parent.exists():
        shutil.rmtree(output_dir.parent)
    exported_model = LengthAwareModel()
    exported = export_to_onnx(
        exported_model,
        OnnxExportConfig(
            run_id="unit_verify_mismatch",
            output_dir=output_dir,
            target_frames=5,
            k=2,
            d=2,
            num_classes=3,
        ),
    )
    changed_model = LengthAwareModel()
    with torch.no_grad():
        changed_model.linear.bias.add_(10.0)

    with pytest.raises(AssertionError, match="ONNX numerical equivalence failed"):
        verify_onnx_equivalence(
            changed_model,
            OnnxVerificationConfig(onnx_path=exported.onnx_path, atol=1e-5),
            keypoints=torch.randn(2, 5, 2, 2),
            lengths=torch.tensor([5, 4], dtype=torch.long),
        )
