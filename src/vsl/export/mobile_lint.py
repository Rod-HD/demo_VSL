"""Static mobile-compatibility lint for exported ONNX graphs.

Validates: Requirements 12.1, 12.4.
Design: Component 9 Export Pipeline - Mobile compatibility.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from vsl.common.paths import PROJECT_ROOT, assert_under_root

__all__ = [
    "COREML_SUPPORTED_OPS",
    "TFLITE_SUPPORTED_OPS",
    "MobileLintConfig",
    "MobileLintResult",
    "lint_onnx_mobile_compatibility",
]


TFLITE_SUPPORTED_OPS = frozenset(
    {
        "Abs",
        "Add",
        "ArgMax",
        "AveragePool",
        "BatchNormalization",
        "Cast",
        "Concat",
        "Constant",
        "Conv",
        "Div",
        "Equal",
        "Erf",
        "Exp",
        "Flatten",
        "Gather",
        "Gemm",
        "GlobalAveragePool",
        "Greater",
        "Identity",
        "LayerNormalization",
        "Less",
        "Log",
        "MatMul",
        "Max",
        "Mul",
        "Neg",
        "Not",
        "Pad",
        "Pow",
        "Reciprocal",
        "ReduceMean",
        "ReduceSum",
        "Relu",
        "Reshape",
        "Sigmoid",
        "Slice",
        "Softmax",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Tanh",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)


COREML_SUPPORTED_OPS = frozenset(
    {
        "Abs",
        "Add",
        "ArgMax",
        "AveragePool",
        "BatchNormalization",
        "Cast",
        "Concat",
        "Constant",
        "Conv",
        "Div",
        "Equal",
        "Erf",
        "Exp",
        "Flatten",
        "Gather",
        "Gemm",
        "GlobalAveragePool",
        "Greater",
        "Identity",
        "LayerNormalization",
        "Less",
        "Log",
        "MatMul",
        "Max",
        "Mul",
        "Neg",
        "Not",
        "Pad",
        "Pow",
        "Reciprocal",
        "ReduceMean",
        "ReduceSum",
        "Relu",
        "Reshape",
        "Sigmoid",
        "Slice",
        "Softmax",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Tanh",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)


@dataclass(frozen=True, slots=True)
class MobileLintConfig:
    onnx_path: str | Path
    report_path: str | Path | None = None
    architecture: str | None = None
    tflite_supported_ops: Sequence[str] = TFLITE_SUPPORTED_OPS
    coreml_supported_ops: Sequence[str] = COREML_SUPPORTED_OPS


@dataclass(frozen=True, slots=True)
class MobileLintResult:
    onnx_path: str
    report_path: Path | None
    architecture: str | None
    mobile_compatible: bool
    unsupported_ops: list[str]
    op_types: list[str]
    op_report: list[dict[str, object]]


def lint_onnx_mobile_compatibility(config: MobileLintConfig) -> MobileLintResult:
    """Return whether every ONNX op is supported by both TFLite and CoreML allow-lists."""

    onnx_path = _resolve_existing_file(config.onnx_path)
    tflite_ops = {str(op) for op in config.tflite_supported_ops}
    coreml_ops = {str(op) for op in config.coreml_supported_ops}

    import onnx

    model = onnx.load(str(onnx_path))
    op_types = [str(node.op_type) for node in model.graph.node]
    unique_ops = sorted(set(op_types))
    unsupported_ops = [
        op for op in unique_ops if op not in tflite_ops or op not in coreml_ops
    ]
    op_report = [
        {
            "op_type": op,
            "count": int(op_types.count(op)),
            "supported_by_tflite": bool(op in tflite_ops),
            "supported_by_coreml": bool(op in coreml_ops),
            "mobile_compatible": bool(op in tflite_ops and op in coreml_ops),
        }
        for op in unique_ops
    ]
    report_path = _resolve_output_file(config.report_path) if config.report_path else None
    result = MobileLintResult(
        onnx_path=str(onnx_path),
        report_path=report_path,
        architecture=config.architecture,
        mobile_compatible=not unsupported_ops,
        unsupported_ops=unsupported_ops,
        op_types=unique_ops,
        op_report=op_report,
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(result)
        payload["report_path"] = str(report_path)
        report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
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
