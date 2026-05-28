"""Size budget checks for exported ONNX artifacts.

Validates: Requirement 12.2.
Design: Component 9 Export Pipeline - Size budget.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

from vsl.common.paths import PROJECT_ROOT, assert_under_root

__all__ = [
    "SizeBudgetConfig",
    "SizeBudgetResult",
    "check_onnx_size_budget",
]


BYTES_PER_MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class SizeBudgetConfig:
    onnx_path: str | Path
    mobile_budget_mb: float = 50.0
    report_path: str | Path | None = None
    architecture: str | None = None


@dataclass(frozen=True, slots=True)
class SizeBudgetResult:
    onnx_path: str
    report_path: Path | None
    architecture: str | None
    mobile_budget_mb: float
    size_bytes: int
    size_mb: float
    within_budget: bool
    warning_message: str | None


def check_onnx_size_budget(config: SizeBudgetConfig) -> SizeBudgetResult:
    """Check an exported FP32 ONNX artifact against the mobile size budget.

    A budget violation emits a warning and returns ``within_budget=False``. It
    intentionally does not raise, because Requirement 12.2 only requires the
    export pipeline to warn on oversize artifacts.
    """

    if config.mobile_budget_mb <= 0:
        raise ValueError("mobile_budget_mb must be > 0")

    onnx_path = _resolve_existing_file(config.onnx_path)
    size_bytes = onnx_path.stat().st_size
    size_mb = size_bytes / BYTES_PER_MIB
    within_budget = size_mb <= float(config.mobile_budget_mb)
    warning_message = None
    if not within_budget:
        warning_message = (
            f"ONNX artifact {onnx_path} is {size_mb:.2f} MB, which exceeds the "
            f"mobile budget of {float(config.mobile_budget_mb):.2f} MB."
        )
        warnings.warn(warning_message, UserWarning, stacklevel=2)

    report_path = _resolve_output_file(config.report_path) if config.report_path else None
    result = SizeBudgetResult(
        onnx_path=str(onnx_path),
        report_path=report_path,
        architecture=config.architecture,
        mobile_budget_mb=float(config.mobile_budget_mb),
        size_bytes=int(size_bytes),
        size_mb=float(size_mb),
        within_budget=bool(within_budget),
        warning_message=warning_message,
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
