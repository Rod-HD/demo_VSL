from __future__ import annotations

import json
import shutil

import numpy as np
import torch
from torch import nn

from vsl.common.paths import PROJECT_ROOT
from vsl.export.quantize import Int8QuantizationConfig, quantize_onnx_int8, top1_accuracy_delta
from vsl.export.to_onnx import OnnxExportConfig, export_to_onnx


class LengthAwareModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_classes = 3
        self.linear = nn.Linear(4, 3)

    def forward(self, keypoints: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pooled = keypoints.flatten(start_dim=2).sum(dim=1) / lengths.to(keypoints.dtype)[:, None]
        return self.linear(pooled)


def test_quantize_onnx_int8_writes_qdq_model_and_metadata() -> None:
    output_dir = PROJECT_ROOT / "runs" / "_unit_export_quantize" / "exports"
    if output_dir.parent.exists():
        shutil.rmtree(output_dir.parent)
    model = LengthAwareModel()
    exported = export_to_onnx(
        model,
        OnnxExportConfig(
            run_id="unit_quantize",
            output_dir=output_dir,
            target_frames=5,
            k=2,
            d=2,
            num_classes=3,
        ),
    )
    calibration_batches = [
        {
            "keypoints": np.random.randn(2, 5, 2, 2).astype(np.float32),
            "lengths": np.array([5, 4], dtype=np.int64),
        },
        {
            "keypoints": np.random.randn(1, 5, 2, 2).astype(np.float32),
            "lengths": np.array([3], dtype=np.int64),
        },
    ]

    result = quantize_onnx_int8(
        Int8QuantizationConfig(
            onnx_path=exported.onnx_path,
            output_path=output_dir / "model.int8.onnx",
            metadata_path=output_dir / "model.int8.onnx.meta.json",
            top1_before=0.8,
            top1_after=0.75,
        ),
        calibration_batches=calibration_batches,
    )

    assert result.quantized_onnx_path.is_file()
    assert result.metadata_path.is_file()
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["quant_format"] == "QDQ"
    assert metadata["calibration_num_batches"] == 2
    assert metadata["top_1_delta"] == -0.05
    assert metadata["source_onnx_path"] == str(exported.onnx_path)


def test_top1_accuracy_delta() -> None:
    labels = np.array([0, 1, 1, 2])
    before = np.array(
        [
            [0.9, 0.1, 0.0],
            [0.1, 0.8, 0.1],
            [0.2, 0.7, 0.1],
            [0.7, 0.2, 0.1],
        ],
        dtype=np.float32,
    )
    after = np.array(
        [
            [0.9, 0.1, 0.0],
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.7, 0.2, 0.1],
        ],
        dtype=np.float32,
    )

    assert top1_accuracy_delta(before, after, labels) == -0.25
