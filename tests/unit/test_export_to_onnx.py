from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from torch import nn

from vsl.common.paths import PROJECT_ROOT
from vsl.export.to_onnx import OnnxExportConfig, build_model_from_run_config, export_to_onnx


class TinyExportModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_classes = 3
        self.linear = nn.Linear(4, 3)

    def forward(self, keypoints: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        del lengths
        return self.linear(keypoints.flatten(start_dim=2).mean(dim=1))


def test_export_to_onnx_writes_model_and_metadata(tmp_path: Path) -> None:
    del tmp_path
    model = TinyExportModel()
    output_dir = PROJECT_ROOT / "runs" / "_unit_export_to_onnx" / "exports"
    if output_dir.parent.exists():
        shutil.rmtree(output_dir.parent)

    result = export_to_onnx(
        model,
        OnnxExportConfig(
            run_id="unit_export",
            output_dir=output_dir,
            target_frames=5,
            k=2,
            d=2,
            num_classes=3,
            dynamic_time=True,
        ),
    )

    assert result.onnx_path.is_file()
    assert result.metadata_path.is_file()
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["run_id"] == "unit_export"
    assert metadata["opset_version"] == 17
    assert metadata["input_names"] == ["keypoints", "lengths"]
    assert metadata["output_names"] == ["logits"]
    assert metadata["input_shapes"]["keypoints"] == [1, 5, 2, 2]
    assert metadata["input_shapes"]["lengths"] == [1]
    assert metadata["output_shapes"]["logits"] == [1, 3]
    assert metadata["dynamic_axes"]["keypoints"] == {"0": "batch", "1": "time"}
    assert metadata["dynamic_axes"]["lengths"] == {"0": "batch"}
    assert metadata["dynamic_axes"]["logits"] == {"0": "batch"}


def test_build_model_from_run_config_supports_selected_transformer() -> None:
    model = build_model_from_run_config(
        {
            "model": {
                "architecture": "transformer",
                "k": 63,
                "d": 2,
                "num_classes": 336,
                "d_model": 64,
                "num_layers": 1,
                "nhead": 8,
                "dim_feedforward": 128,
                "dropout": 0.1,
            }
        }
    )

    assert model.num_classes == 336
    out = model(torch.randn(2, 30, 63, 2), torch.tensor([30, 24]))
    assert out.shape == (2, 336)
