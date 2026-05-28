"""CLI driver for keypoint augmentation.

Validates: Requirements 4.1, 4.5, 4.6.
Design: Component 4 Augmentation Pipeline.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from omegaconf import OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vsl.augmentation import build_transforms, run_augmentation_pipeline  # noqa: E402
from vsl.common.config import dump_resolved, load_run  # noqa: E402
from vsl.common.logging import setup as setup_logging  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.common.seeding import seed_all  # noqa: E402


_LOGGER = logging.getLogger("vsl.scripts.run_augmentation")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_augmentation.py",
        description="Run configured keypoint augmentation over keypoint caches.",
    )
    parser.add_argument("--config", required=True, help="Run YAML path.")
    parser.add_argument("--backend", action="append", default=None, help="Backend to augment.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print planned work.")
    parser.add_argument("overrides", nargs="*", help="Optional OmegaConf dotlist overrides.")
    return parser


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 60)
    print("Augmentation pipeline summary")
    print("-" * 60)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("=" * 60)


def _run(cfg: Any, *, selected_backends: set[str] | None, dry_run: bool) -> dict[str, Any]:
    augmentation_cfg = OmegaConf.select(cfg, "augmentation")
    if augmentation_cfg is None:
        raise ValueError("Run config is missing augmentation section")

    manifest_path = _resolve_path(OmegaConf.select(augmentation_cfg, "manifest_path"))
    keypoint_root = _resolve_path(OmegaConf.select(augmentation_cfg, "keypoint_root", default="data/keypoints"))
    output_root = _resolve_path(OmegaConf.select(augmentation_cfg, "output_root", default="data/augmented"))
    min_samples = int(OmegaConf.select(augmentation_cfg, "min_samples_per_class", default=30))
    transform_configs = OmegaConf.to_container(
        OmegaConf.select(augmentation_cfg, "transforms", default=[]), resolve=True
    )
    backend_names = OmegaConf.to_container(
        OmegaConf.select(augmentation_cfg, "backends", default=[]), resolve=True
    )
    if not isinstance(transform_configs, list):
        raise ValueError("augmentation.transforms must be a list")
    if not isinstance(backend_names, list) or not backend_names:
        raise ValueError("augmentation.backends must contain at least one backend")

    transforms = build_transforms(transform_configs)
    manifest = pd.read_parquet(manifest_path)
    seed = int(cfg["seed"])

    summaries: list[dict[str, Any]] = []
    for backend in [str(name) for name in backend_names]:
        if selected_backends is not None and backend not in selected_backends:
            continue
        summaries.append(
            run_augmentation_pipeline(
                manifest,
                backend=backend,
                keypoint_root=keypoint_root,
                output_root=output_root,
                transforms=transforms,
                min_samples_per_class=min_samples,
                seed=seed,
                dry_run=dry_run,
            )
        )
    if not summaries:
        raise ValueError("No configured augmentation backend matched selection")

    return {
        "dry_run": bool(dry_run),
        "manifest_path": str(manifest_path),
        "keypoint_root": str(keypoint_root),
        "output_root": str(output_root),
        "backends": [item["backend"] for item in summaries],
        "planned_augmented": sum(int(item["planned_augmented"]) for item in summaries),
        "written": sum(int(item["written"]) for item in summaries),
    }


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
        summary = _run(
            cfg,
            selected_backends=set(args.backend) if args.backend else None,
            dry_run=bool(args.dry_run),
        )
    except Exception as exc:
        _LOGGER.exception("Augmentation pipeline failed: %s", exc)
        sys.stderr.write(f"ERROR: augmentation pipeline failed: {type(exc).__name__}: {exc}\n")
        return 1

    _print_summary(summary)
    _LOGGER.info("Augmentation pipeline summary", extra=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
