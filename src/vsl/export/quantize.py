"""INT8 post-training quantization helpers for ONNX exports.

Validates: Requirement 8.4.
Design: Component 9 Export Pipeline - Quantization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from vsl.common.paths import PROJECT_ROOT, assert_under_root

__all__ = [
    "Int8QuantizationConfig",
    "Int8QuantizationResult",
    "quantize_onnx_int8",
    "top1_accuracy",
    "top1_accuracy_delta",
]


@dataclass(frozen=True, slots=True)
class Int8QuantizationConfig:
    onnx_path: str | Path
    output_path: str | Path | None = None
    metadata_path: str | Path | None = None
    activation_type: str = "QInt8"
    weight_type: str = "QInt8"
    per_channel: bool = False
    reduce_range: bool = False
    top1_before: float | None = None
    top1_after: float | None = None
    calibration_method: str = "MinMax"
    providers: Sequence[str] = ("CPUExecutionProvider",)


@dataclass(frozen=True, slots=True)
class Int8QuantizationResult:
    source_onnx_path: Path
    quantized_onnx_path: Path
    metadata_path: Path
    metadata: dict[str, object]


def quantize_onnx_int8(
    config: Int8QuantizationConfig,
    *,
    calibration_batches: Iterable[Mapping[str, np.ndarray]],
) -> Int8QuantizationResult:
    """Quantize an ONNX model to INT8 QDQ using static PTQ calibration data."""

    source_path = _resolve_existing_file(config.onnx_path)
    output_path = _resolve_output_file(config.output_path or source_path.with_name("model.int8.onnx"))
    metadata_path = _resolve_output_file(
        config.metadata_path or output_path.with_name(output_path.name + ".meta.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    batches = [_normalise_batch(batch) for batch in calibration_batches]
    if not batches:
        raise ValueError("calibration_batches must contain at least one batch")

    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    activation_type = _quant_type(config.activation_type, QuantType)
    weight_type = _quant_type(config.weight_type, QuantType)
    calibrate_method = _calibration_method(config.calibration_method, CalibrationMethod)

    quantize_static(
        model_input=str(source_path),
        model_output=str(output_path),
        calibration_data_reader=_StaticCalibrationDataReader(batches),
        quant_format=QuantFormat.QDQ,
        per_channel=bool(config.per_channel),
        reduce_range=bool(config.reduce_range),
        activation_type=activation_type,
        weight_type=weight_type,
        calibrate_method=calibrate_method,
        calibration_providers=list(config.providers),
    )

    top_1_delta = None
    if config.top1_before is not None and config.top1_after is not None:
        top_1_delta = round(float(config.top1_after) - float(config.top1_before), 12)
    metadata: dict[str, object] = {
        "source_onnx_path": str(source_path),
        "quantized_onnx_path": str(output_path),
        "quant_format": "QDQ",
        "activation_type": config.activation_type,
        "weight_type": config.weight_type,
        "per_channel": bool(config.per_channel),
        "reduce_range": bool(config.reduce_range),
        "calibration_method": config.calibration_method,
        "calibration_num_batches": len(batches),
        "top1_before": config.top1_before,
        "top1_after": config.top1_after,
        "top_1_delta": top_1_delta,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return Int8QuantizationResult(
        source_onnx_path=source_path,
        quantized_onnx_path=output_path,
        metadata_path=metadata_path,
        metadata=metadata,
    )


def top1_accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    """Return top-1 accuracy for a logits/probabilities matrix."""

    scores = np.asarray(logits)
    targets = np.asarray(labels)
    if scores.ndim != 2:
        raise ValueError(f"logits must have shape (N, C), got {scores.shape}")
    if targets.ndim != 1 or targets.shape[0] != scores.shape[0]:
        raise ValueError("labels must have shape (N,) matching logits")
    if scores.shape[0] == 0:
        return 0.0
    return float((scores.argmax(axis=1) == targets).mean())


def top1_accuracy_delta(before_logits: np.ndarray, after_logits: np.ndarray, labels: np.ndarray) -> float:
    """Return ``top1(after) - top1(before)`` rounded for stable metadata."""

    before = top1_accuracy(before_logits, labels)
    after = top1_accuracy(after_logits, labels)
    return round(after - before, 12)


from onnxruntime.quantization import CalibrationDataReader


class _StaticCalibrationDataReader(CalibrationDataReader):
    def __init__(self, batches: Sequence[dict[str, np.ndarray]]) -> None:
        self._batches = list(batches)
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._batches):
            return None
        batch = self._batches[self._index]
        self._index += 1
        return batch

    def rewind(self) -> None:
        self._index = 0


def _normalise_batch(batch: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not batch:
        raise ValueError("calibration batch must not be empty")
    normalised: dict[str, np.ndarray] = {}
    for name, value in batch.items():
        array = np.asarray(value)
        if array.dtype.kind == "f":
            array = array.astype(np.float32)
        elif array.dtype.kind in {"i", "u"}:
            array = array.astype(np.int64)
        normalised[str(name)] = array
    return normalised


def _quant_type(name: str, quant_type_cls: object) -> object:
    try:
        return getattr(quant_type_cls, str(name))
    except AttributeError as exc:
        raise ValueError(f"Unsupported quantization type {name!r}") from exc


def _calibration_method(name: str, calibration_method_cls: object) -> object:
    try:
        return getattr(calibration_method_cls, str(name))
    except AttributeError as exc:
        raise ValueError(f"Unsupported calibration method {name!r}") from exc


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
