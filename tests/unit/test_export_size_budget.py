from __future__ import annotations

import json
import shutil

import pytest

from vsl.common.paths import PROJECT_ROOT
from vsl.export.size_budget import SizeBudgetConfig, check_onnx_size_budget


def test_size_budget_passes_and_writes_report() -> None:
    root = PROJECT_ROOT / "runs" / "_unit_size_budget_pass"
    if root.exists():
        shutil.rmtree(root)
    onnx_path = root / "model.onnx"
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(b"0" * 1024)

    result = check_onnx_size_budget(
        SizeBudgetConfig(
            onnx_path=onnx_path,
            mobile_budget_mb=1.0,
            report_path=root / "size_budget.json",
            architecture="unit",
        )
    )

    assert result.within_budget is True
    assert result.warning_message is None
    assert result.size_bytes == 1024
    assert result.report_path is not None and result.report_path.is_file()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["within_budget"] is True
    assert report["mobile_budget_mb"] == 1.0
    assert report["architecture"] == "unit"


def test_size_budget_warns_without_failing_when_over_budget() -> None:
    root = PROJECT_ROOT / "runs" / "_unit_size_budget_fail"
    if root.exists():
        shutil.rmtree(root)
    onnx_path = root / "model.onnx"
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(b"0" * 2048)

    with pytest.warns(UserWarning, match="exceeds the mobile budget"):
        result = check_onnx_size_budget(
            SizeBudgetConfig(
                onnx_path=onnx_path,
                mobile_budget_mb=0.001,
                report_path=root / "size_budget.json",
            )
        )

    assert result.within_budget is False
    assert result.warning_message is not None
    assert result.size_bytes == 2048
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["within_budget"] is False
    assert "exceeds the mobile budget" in report["warning_message"]


def test_size_budget_rejects_non_positive_budget() -> None:
    with pytest.raises(ValueError, match="mobile_budget_mb must be > 0"):
        check_onnx_size_budget(SizeBudgetConfig(onnx_path="runs/missing.onnx", mobile_budget_mb=0))
