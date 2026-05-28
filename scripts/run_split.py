"""CLI driver for signer-aware dataset splitting.

Validates: Requirements 5.4, 5.5.
Design: Component 5 Splitting Pipeline.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from omegaconf import OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vsl.common.config import dump_resolved, load_run  # noqa: E402
from vsl.common.logging import setup as setup_logging  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.common.seeding import seed_all  # noqa: E402
from vsl.splitting import build_splitter, default_split_output, run_splitting_pipeline  # noqa: E402


_LOGGER = logging.getLogger("vsl.scripts.run_split")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_split.py",
        description="Create a versioned train/val/test split manifest.",
    )
    parser.add_argument("--config", required=True, help="Run YAML path.")
    parser.add_argument("overrides", nargs="*", help="Optional OmegaConf dotlist overrides.")
    return parser


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 60)
    print("Splitting pipeline summary")
    print("-" * 60)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("=" * 60)


def _run(cfg: Any) -> dict[str, Any]:
    split_cfg = OmegaConf.select(cfg, "split")
    if split_cfg is None:
        raise ValueError("Run config is missing split section")
    manifest_path = _resolve_path(OmegaConf.select(split_cfg, "manifest_path"))
    split_id = str(OmegaConf.select(split_cfg, "split_id", default=cfg["run_id"]))
    output_path_raw = OmegaConf.select(split_cfg, "output_path", default=None)
    output_path = _resolve_path(output_path_raw) if output_path_raw else default_split_output(split_id)
    splitter_cfg = OmegaConf.to_container(OmegaConf.select(split_cfg, "splitter"), resolve=True)
    if not isinstance(splitter_cfg, dict):
        raise ValueError("split.splitter must be a mapping")
    splitter = build_splitter(splitter_cfg)

    result = run_splitting_pipeline(
        manifest_path=manifest_path,
        output_path=output_path,
        splitter=splitter,
        seed=int(cfg["seed"]),
    )
    summary = result.summary()
    summary["manifest_path"] = str(manifest_path)
    summary["output_path"] = str(output_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    try:
        cfg = load_run(config_path, dotlist=list(args.overrides))
    except Exception as exc:
        sys.stderr.write(f"ERROR: failed to load config {config_path}: {exc}\n")
        return 2

    run_id = str(cfg["run_id"])
    run_dir = assert_under_root(PROJECT_ROOT / "runs" / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir, level=str(OmegaConf.select(cfg, "logging.level", default="INFO")))
    dump_resolved(cfg, run_dir)
    seed_all(int(cfg["seed"]))

    try:
        summary = _run(cfg)
    except Exception as exc:
        _LOGGER.exception("Splitting pipeline failed: %s", exc)
        sys.stderr.write(f"ERROR: splitting pipeline failed: {type(exc).__name__}: {exc}\n")
        return 1

    _print_summary(summary)
    _LOGGER.info("Splitting pipeline summary", extra=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
