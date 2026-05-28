"""CLI driver for evaluating saved logits against labels.

Validates: Requirements 7.1, 7.5.
Design: Component 8 Evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from omegaconf import OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vsl.common.config import load_run  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.eval import (  # noqa: E402
    append_benchmark_row,
    compute_confusion_matrix,
    macro_f1,
    per_class_report,
    top_k_accuracy,
    write_confusion_matrix,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_eval.py", description="Evaluate logits and write reports.")
    parser.add_argument("--config", required=True, help="Run YAML path.")
    parser.add_argument("overrides", nargs="*", help="Optional OmegaConf dotlist overrides.")
    return parser


def _resolve_path(raw: str | Path | None) -> Path | None:
    if raw is None or str(raw).lower() == "none":
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _run(cfg: Any) -> dict[str, Any]:
    eval_cfg = OmegaConf.select(cfg, "eval")
    if eval_cfg is None:
        raise ValueError("Run config is missing eval section")
    logits_path = _resolve_path(OmegaConf.select(eval_cfg, "logits_path"))
    labels_path = _resolve_path(OmegaConf.select(eval_cfg, "labels_path"))
    if logits_path is None or labels_path is None:
        raise ValueError("eval.logits_path and eval.labels_path are required")

    output_dir = _resolve_path(OmegaConf.select(eval_cfg, "output_dir", default=f"runs/{cfg['run_id']}"))
    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    num_classes = int(OmegaConf.select(eval_cfg, "num_classes"))
    logits = np.load(logits_path)
    labels = np.load(labels_path).astype(np.int64)
    preds = logits.argmax(axis=1)

    metrics = {
        "top1": top_k_accuracy(logits, labels, 1),
        "top5": top_k_accuracy(logits, labels, 5),
        "macro_f1": macro_f1(preds, labels, num_classes),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    per_class_report(preds, labels, num_classes).to_csv(output_dir / "per_class_report.csv", index=False)
    matrix = compute_confusion_matrix(preds, labels, num_classes)
    write_confusion_matrix(
        matrix,
        csv_path=output_dir / "confusion_matrix.csv",
        png_path=output_dir / "confusion_matrix.png",
    )

    benchmark_cfg = OmegaConf.to_container(OmegaConf.select(eval_cfg, "benchmark", default={}), resolve=True)
    row = dict(benchmark_cfg) if isinstance(benchmark_cfg, dict) else {}
    row.update(metrics)
    row["seed"] = int(cfg["seed"])
    row["run_id"] = str(cfg["run_id"])
    append_benchmark_row(
        _resolve_path(OmegaConf.select(eval_cfg, "benchmark_path", default="runs/benchmark.csv")),
        row,
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    try:
        cfg = load_run(config_path, dotlist=list(args.overrides))
        metrics = _run(cfg)
    except Exception as exc:
        sys.stderr.write(f"ERROR: evaluation failed: {type(exc).__name__}: {exc}\n")
        return 1
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
