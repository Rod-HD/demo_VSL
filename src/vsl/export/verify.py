"""Numerical equivalence checks for ONNX exports.

Validates: Requirements 8.2, 8.5.
Design: Component 9 Export Pipeline - Numerical equivalence test.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from vsl.common.paths import PROJECT_ROOT, assert_under_root

__all__ = [
    "OnnxRuntimeError",
    "OnnxVerificationConfig",
    "OnnxVerificationResult",
    "verify_onnx_equivalence",
]


class OnnxRuntimeError(RuntimeError):
    """Raised when ONNX Runtime cannot execute an exported model."""


@dataclass(frozen=True, slots=True)
class OnnxVerificationConfig:
    onnx_path: str | Path
    atol: float = 1e-5
    rtol: float = 1e-5
    providers: Sequence[str] = ("CPUExecutionProvider",)
    input_keypoints_name: str = "keypoints"
    input_lengths_name: str = "lengths"
    output_name: str = "logits"
    architecture: str | None = None
    report_path: str | Path | None = None


@dataclass(frozen=True, slots=True)
class OnnxVerificationResult:
    passed: bool
    onnx_path: str
    max_abs_error: float
    mean_abs_error: float
    atol: float
    rtol: float
    torch_output_shape: list[int]
    onnx_output_shape: list[int]
    provider: str


def verify_onnx_equivalence(
    model: nn.Module,
    config: OnnxVerificationConfig,
    *,
    keypoints: torch.Tensor,
    lengths: torch.Tensor,
    device: str | torch.device = "cpu",
) -> OnnxVerificationResult:
    """Run PyTorch and ONNX Runtime on one batch and assert numerical agreement."""

    onnx_path = _resolve_existing_file(config.onnx_path)
    if config.atol < 0 or config.rtol < 0:
        raise ValueError("atol and rtol must be non-negative")
    if keypoints.ndim != 4:
        raise ValueError(f"keypoints must have shape (B, T, K, D), got {tuple(keypoints.shape)}")
    if lengths.ndim != 1 or lengths.shape[0] != keypoints.shape[0]:
        raise ValueError("lengths must have shape (B,) matching keypoints batch size")

    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    model.eval()
    keypoints = keypoints.to(device=resolved_device, dtype=torch.float32)
    lengths = lengths.to(device=resolved_device, dtype=torch.long)

    with torch.no_grad():
        torch_output = model(keypoints, lengths).detach().cpu().numpy()

    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=list(config.providers))
        session_inputs = {item.name for item in session.get_inputs()}
        feed: dict[str, np.ndarray] = {}
        if config.input_keypoints_name in session_inputs:
            feed[config.input_keypoints_name] = keypoints.detach().cpu().numpy().astype(np.float32)
        if config.input_lengths_name in session_inputs:
            feed[config.input_lengths_name] = lengths.detach().cpu().numpy().astype(np.int64)
        if not feed:
            raise OnnxRuntimeError("ONNX model exposes no supported inputs")
        output_names = [config.output_name]
        session_output_names = {item.name for item in session.get_outputs()}
        if config.output_name not in session_output_names:
            output_names = [session.get_outputs()[0].name]
        onnx_output = session.run(output_names, feed)[0]
        provider = session.get_providers()[0] if session.get_providers() else "unknown"
    except Exception as exc:
        architecture = f" for architecture {config.architecture}" if config.architecture else ""
        raise OnnxRuntimeError(
            f"ONNX Runtime failed{architecture} while executing {onnx_path}: {exc}"
        ) from exc

    if torch_output.shape != onnx_output.shape:
        raise AssertionError(
            "ONNX numerical equivalence failed: output shape mismatch "
            f"torch={torch_output.shape}, onnx={onnx_output.shape}"
        )
    abs_error = np.abs(torch_output - onnx_output)
    max_abs_error = float(abs_error.max()) if abs_error.size else 0.0
    mean_abs_error = float(abs_error.mean()) if abs_error.size else 0.0
    passed = bool(np.allclose(torch_output, onnx_output, atol=config.atol, rtol=config.rtol))
    result = OnnxVerificationResult(
        passed=passed,
        onnx_path=str(onnx_path),
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        atol=float(config.atol),
        rtol=float(config.rtol),
        torch_output_shape=[int(x) for x in torch_output.shape],
        onnx_output_shape=[int(x) for x in onnx_output.shape],
        provider=str(provider),
    )
    if config.report_path is not None:
        report_path = _resolve_output_file(config.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    if not passed:
        raise AssertionError(
            "ONNX numerical equivalence failed: "
            f"max_abs_error={max_abs_error:.8g}, mean_abs_error={mean_abs_error:.8g}, "
            f"atol={config.atol}, rtol={config.rtol}"
        )
    return result


def _resolve_existing_file(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = assert_under_root(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _resolve_output_file(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)
