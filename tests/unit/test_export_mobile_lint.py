from __future__ import annotations

import json
import shutil
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from vsl.common.paths import PROJECT_ROOT
from vsl.export.mobile_lint import MobileLintConfig, lint_onnx_mobile_compatibility


def _write_model(path: Path, op_type: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    node = helper.make_node(op_type, ["x"], ["y"])
    graph = helper.make_graph([node], f"{op_type}Graph", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, path)
    return path


def test_lint_mobile_compatibility_passes_for_intersection_ops() -> None:
    root = PROJECT_ROOT / "runs" / "_unit_mobile_lint_pass"
    if root.exists():
        shutil.rmtree(root)
    onnx_path = _write_model(root / "model.onnx", "Relu")

    result = lint_onnx_mobile_compatibility(
        MobileLintConfig(
            onnx_path=onnx_path,
            report_path=root / "mobile_lint.json",
            architecture="unit",
        )
    )

    assert result.mobile_compatible is True
    assert result.unsupported_ops == []
    assert result.report_path is not None and result.report_path.is_file()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["mobile_compatible"] is True
    assert report["op_report"][0]["op_type"] == "Relu"
    assert report["op_report"][0]["supported_by_tflite"] is True
    assert report["op_report"][0]["supported_by_coreml"] is True


def test_lint_mobile_compatibility_fails_for_ops_outside_intersection() -> None:
    root = PROJECT_ROOT / "runs" / "_unit_mobile_lint_fail"
    if root.exists():
        shutil.rmtree(root)
    onnx_path = _write_model(root / "model.onnx", "NonMaxSuppression")

    result = lint_onnx_mobile_compatibility(
        MobileLintConfig(
            onnx_path=onnx_path,
            report_path=root / "mobile_lint.json",
            tflite_supported_ops=frozenset({"Relu"}),
            coreml_supported_ops=frozenset({"Relu"}),
        )
    )

    assert result.mobile_compatible is False
    assert result.unsupported_ops == ["NonMaxSuppression"]
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["mobile_compatible"] is False
    assert report["unsupported_ops"] == ["NonMaxSuppression"]
