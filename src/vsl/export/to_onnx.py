"""ONNX export helpers for trained sign classifiers.

Validates: Requirements 8.1, 8.3.
Design: Component 9 Export Pipeline - ONNX export.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from torch import nn

from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.models import (
    BiLSTMClassifier,
    BiLSTMConfig,
    STGCNClassifier,
    STGCNConfig,
    TransformerClassifier,
    TransformerConfig,
)

__all__ = [
    "OnnxExportConfig",
    "OnnxExportResult",
    "build_model_from_run_config",
    "export_to_onnx",
    "load_checkpoint_state_dict",
]


@dataclass(frozen=True, slots=True)
class OnnxExportConfig:
    run_id: str
    output_dir: str | Path
    target_frames: int
    k: int
    d: int
    num_classes: int
    opset_version: int = 17
    dynamic_time: bool = False
    input_keypoints_name: str = "keypoints"
    input_lengths_name: str = "lengths"
    output_name: str = "logits"
    checkpoint_path: str | Path | None = None
    architecture: str | None = None
    schema_name: str | None = None


@dataclass(frozen=True, slots=True)
class OnnxExportResult:
    onnx_path: Path
    metadata_path: Path
    metadata: dict[str, Any]


def export_to_onnx(
    model: nn.Module,
    config: OnnxExportConfig,
    *,
    device: str | torch.device = "cpu",
) -> OnnxExportResult:
    """Export ``model`` to ONNX and write a metadata sidecar."""

    if config.target_frames < 1:
        raise ValueError("target_frames must be >= 1")
    if config.k < 1 or config.d < 2 or config.num_classes < 1:
        raise ValueError("k, d, and num_classes must be positive; d must be >= 2")
    if config.opset_version < 17:
        raise ValueError("opset_version must be >= 17")
    if not config.run_id:
        raise ValueError("run_id must be non-empty")

    output_dir = _resolve_output_dir(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = assert_under_root(output_dir / "model.onnx")
    metadata_path = assert_under_root(output_dir / "model.onnx.meta.json")

    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    model.eval()

    keypoints = torch.zeros(
        (1, int(config.target_frames), int(config.k), int(config.d)),
        dtype=torch.float32,
        device=resolved_device,
    )
    lengths = torch.full(
        (1,),
        int(config.target_frames),
        dtype=torch.long,
        device=resolved_device,
    )
    input_names = [config.input_keypoints_name, config.input_lengths_name]
    output_names = [config.output_name]
    dynamic_axes: dict[str, dict[int, str]] = {
        config.input_keypoints_name: {0: "batch"},
        config.input_lengths_name: {0: "batch"},
        config.output_name: {0: "batch"},
    }
    if config.dynamic_time:
        dynamic_axes[config.input_keypoints_name][1] = "time"

    with torch.no_grad():
        output = model(keypoints, lengths)

    torch.onnx.export(
        model,
        (keypoints, lengths),
        str(onnx_path),
        export_params=True,
        opset_version=int(config.opset_version),
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    metadata = {
        "run_id": str(config.run_id),
        "checkpoint_path": str(config.checkpoint_path) if config.checkpoint_path else None,
        "onnx_path": str(onnx_path),
        "opset_version": int(config.opset_version),
        "input_names": input_names,
        "output_names": output_names,
        "input_shapes": {
            config.input_keypoints_name: list(keypoints.shape),
            config.input_lengths_name: list(lengths.shape),
        },
        "output_shapes": {
            config.output_name: list(output.shape),
        },
        "dynamic_axes": dynamic_axes,
        "target_frames": int(config.target_frames),
        "model": {
            "architecture": config.architecture,
            "schema_name": config.schema_name,
            "k": int(config.k),
            "d": int(config.d),
            "num_classes": int(config.num_classes),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return OnnxExportResult(onnx_path=onnx_path, metadata_path=metadata_path, metadata=metadata)


def build_model_from_run_config(config: Any) -> nn.Module:
    """Instantiate a classifier from a resolved training run config."""

    arch = str(_select(config, "model.architecture", "bilstm"))
    k = int(_select(config, "model.k"))
    d = int(_select(config, "model.d"))
    num_classes = int(_select(config, "model.num_classes", 546))
    if arch == "bilstm":
        return BiLSTMClassifier(
            BiLSTMConfig(
                k=k,
                d=d,
                num_classes=num_classes,
                d_model=int(_select(config, "model.d_model", 320)),
                hidden_size=int(_select(config, "model.hidden_size", 256)),
                num_layers=int(_select(config, "model.num_layers", 2)),
                dropout=float(_select(config, "model.dropout", 0.1)),
            )
        )
    if arch == "transformer":
        return TransformerClassifier(
            TransformerConfig(
                k=k,
                d=d,
                num_classes=num_classes,
                d_model=int(_select(config, "model.d_model", 320)),
                num_layers=int(_select(config, "model.num_layers", 4)),
                nhead=int(_select(config, "model.nhead", 8)),
                dim_feedforward=int(_select(config, "model.dim_feedforward", 1024)),
                dropout=float(_select(config, "model.dropout", 0.1)),
            )
        )
    if arch == "stgcn":
        channels = tuple(int(x) for x in _select(config, "model.channels", [64, 64, 128, 256]))
        return STGCNClassifier(
            STGCNConfig(
                k=k,
                d=d,
                schema_name=str(_select(config, "model.schema_name")),
                num_classes=num_classes,
                channels=channels,  # type: ignore[arg-type]
                temporal_kernel=int(_select(config, "model.temporal_kernel", 9)),
                dropout=float(_select(config, "model.dropout", 0.1)),
            )
        )
    raise ValueError(f"Unsupported model architecture {arch!r}")


def load_checkpoint_state_dict(model: nn.Module, checkpoint_path: str | Path) -> nn.Module:
    """Load a training checkpoint saved by ``Trainer`` into ``model``."""

    path = _resolve_existing_file(checkpoint_path)
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError(f"{path} does not contain a model state_dict")
    model.load_state_dict(state_dict)
    return model


def _resolve_output_dir(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _resolve_existing_file(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = assert_under_root(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _select(config: Any, key: str, default: Any = None) -> Any:
    try:
        value = OmegaConf.select(config, key, default=default)
        if value is not None:
            return value
    except Exception:
        pass
    current = config
    for part in key.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            if default is not None:
                return default
            raise KeyError(key)
    return current
