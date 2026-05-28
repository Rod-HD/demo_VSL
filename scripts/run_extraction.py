"""CLI driver for keypoint extraction backends.

Validates: Requirements 3.1, 3.6.
Design: Component 3 - Quality and benchmark report.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from omegaconf import OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vsl.common.config import dump_resolved, load_run  # noqa: E402
from vsl.common.logging import setup as setup_logging  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.common.seeding import seed_all  # noqa: E402
from vsl.extractors import (  # noqa: E402
    ExtractionQualityRow,
    MediaPipeHolisticExtractor,
    MMPoseRTMPoseExtractor,
    quality_row,
    save_keypoint_sequence,
    write_benchmark_report,
)
from vsl.extractors.base import KeypointExtractor  # noqa: E402
from vsl.extractors.storage import _sanitize_sample_id  # noqa: E402


_LOGGER = logging.getLogger("vsl.scripts.run_extraction")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_extraction.py",
        description="Run configured keypoint extractors over a manifest.",
    )
    parser.add_argument("--config", required=True, help="Run YAML path.")
    parser.add_argument(
        "--backend",
        action="append",
        default=None,
        help="Limit to one backend name. Can be repeated.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print planned work without extracting frames.",
    )
    parser.add_argument("overrides", nargs="*", help="Optional OmegaConf dotlist overrides.")
    return parser


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _enabled_backends(extraction_cfg: Any, selected: set[str] | None) -> list[dict[str, Any]]:
    raw_backends = OmegaConf.to_container(
        OmegaConf.select(extraction_cfg, "backends", default=[]),
        resolve=True,
    )
    if not isinstance(raw_backends, list) or not raw_backends:
        raise ValueError("extraction.backends must contain at least one backend")

    backends: list[dict[str, Any]] = []
    for item in raw_backends:
        if not isinstance(item, dict):
            raise ValueError(f"backend config must be a mapping, got {item!r}")
        name = str(item.get("name", ""))
        if not name:
            raise ValueError("backend config is missing name")
        if selected is not None and name not in selected:
            continue
        if not bool(item.get("enabled", True)):
            continue
        backends.append(item)
    if not backends:
        raise ValueError("No enabled extraction backends matched the selection")
    return backends


def _video_rows(manifest: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, row in manifest.reset_index(drop=True).iterrows():
        modality = str(row.get("modality", "video"))
        if modality != "video":
            continue
        video_path = row.get("video_path")
        if pd.isna(video_path) or not str(video_path):
            continue
        sample_id = row.get("sample_id")
        if pd.isna(sample_id) or not str(sample_id):
            sample_id = row.get("external_id")
        if pd.isna(sample_id) or not str(sample_id):
            sample_id = f"row_{idx:06d}"
        rows.append({"sample_id": str(sample_id), "video_path": _resolve_path(str(video_path))})
    return rows


def _build_extractor(spec: dict[str, Any]) -> KeypointExtractor:
    name = str(spec["name"])
    schema_name = spec.get("schema_name")
    config_path = _resolve_path(spec.get("config_path"))
    if name == "mediapipe":
        return MediaPipeHolisticExtractor(schema_name=schema_name, config_path=config_path)
    if name == "mmpose":
        return MMPoseRTMPoseExtractor(
            schema_name=schema_name,
            config_path=config_path,
            pose_config=spec.get("pose_config"),
            pose_checkpoint=spec.get("pose_checkpoint"),
            detector_config=spec.get("detector_config"),
            detector_checkpoint=spec.get("detector_checkpoint"),
            device=str(spec.get("device", "cuda:0")),
            use_detector=bool(spec.get("use_detector", True)),
        )
    raise ValueError(f"Unsupported backend {name!r}; expected 'mediapipe' or 'mmpose'")


def _is_continueable_video_error(exc: Exception) -> bool:
    message = str(exc)
    return isinstance(exc, FileNotFoundError) or "Could not open video:" in message


def _write_failure_report(rows: list[dict[str, str]], path: str | Path) -> Path:
    target = _resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    columns = ["backend", "sample_id", "video_path", "error_type", "error_message"]
    pd.DataFrame(rows, columns=columns).to_csv(target, index=False, encoding="utf-8")
    return target


def _run_extraction(
    cfg: Any,
    *,
    selected_backends: set[str] | None,
    limit: int | None,
    dry_run: bool,
) -> dict[str, Any]:
    extraction_cfg = OmegaConf.select(cfg, "extraction")
    if extraction_cfg is None:
        raise ValueError("Run config is missing extraction section")

    manifest_path = _resolve_path(OmegaConf.select(extraction_cfg, "manifest_path"))
    output_root = _resolve_path(OmegaConf.select(extraction_cfg, "output_root", default="data/keypoints"))
    report_path = _resolve_path(
        OmegaConf.select(extraction_cfg, "report_path", default="data/reports/extraction_benchmark.csv")
    )
    failure_report_path = _resolve_path(
        OmegaConf.select(
            extraction_cfg,
            "failure_report_path",
            default="data/reports/extraction_failures.csv",
        )
    )
    skip_existing = bool(OmegaConf.select(extraction_cfg, "skip_existing", default=True))
    continue_on_video_error = bool(
        OmegaConf.select(extraction_cfg, "continue_on_video_error", default=True)
    )
    backends = _enabled_backends(extraction_cfg, selected_backends)

    manifest = pd.read_parquet(manifest_path)
    rows = _video_rows(manifest)
    if limit is not None:
        rows = rows[:limit]

    planned = len(rows) * len(backends)
    summary: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "output_root": str(output_root),
        "report_path": str(report_path),
        "failure_report_path": str(failure_report_path),
        "backends": [b["name"] for b in backends],
        "video_samples": len(rows),
        "planned_jobs": planned,
        "dry_run": dry_run,
        "written": 0,
        "skipped_existing": 0,
        "failed": 0,
    }
    if dry_run:
        return summary

    quality_rows: list[ExtractionQualityRow] = []
    failure_rows: list[dict[str, str]] = []
    for backend_spec in backends:
        backend_name = str(backend_spec["name"])
        extractor = _build_extractor(backend_spec)
        for row in rows:
            sample_id = row["sample_id"]
            npz_path = output_root / backend_name / f"{_sanitize_sample_id(sample_id)}.npz"
            if skip_existing and npz_path.is_file():
                summary["skipped_existing"] += 1
                continue

            started = time.perf_counter()
            try:
                sequence = extractor.extract(row["video_path"])
            except Exception as exc:
                if not continue_on_video_error or not _is_continueable_video_error(exc):
                    _write_failure_report(failure_rows, failure_report_path)
                    raise
                _LOGGER.warning(
                    "Skipping video after extraction failure",
                    extra={
                        "backend": backend_name,
                        "sample_id": sample_id,
                        "video_path": str(row["video_path"]),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )
                failure_rows.append(
                    {
                        "backend": backend_name,
                        "sample_id": sample_id,
                        "video_path": str(row["video_path"]),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }
                )
                summary["failed"] += 1
                continue
            elapsed = time.perf_counter() - started
            save_keypoint_sequence(
                sequence,
                sample_id=sample_id,
                backend=backend_name,
                root=output_root,
            )
            quality_rows.append(
                quality_row(
                    sample_id=sample_id,
                    sequence=sequence,
                    wall_clock_extraction_seconds=elapsed,
                )
            )
            summary["written"] += 1

    report_written = write_benchmark_report(quality_rows, report_path)
    failure_report_written = _write_failure_report(failure_rows, failure_report_path)
    summary["report_written"] = str(report_written)
    summary["failure_report_written"] = str(failure_report_written)
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 60)
    print("Extraction pipeline summary")
    print("-" * 60)
    for key in (
        "dry_run",
        "manifest_path",
        "output_root",
        "report_path",
        "backends",
        "video_samples",
        "planned_jobs",
        "written",
        "skipped_existing",
        "failed",
    ):
        print(f"  {key}: {summary.get(key)}")
    if summary.get("report_written"):
        print(f"  report_written: {summary['report_written']}")
    if summary.get("failure_report_written"):
        print(f"  failure_report_written: {summary['failure_report_written']}")
    print("=" * 60)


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
        summary = _run_extraction(
            cfg,
            selected_backends=set(args.backend) if args.backend else None,
            limit=args.limit,
            dry_run=bool(args.dry_run),
        )
    except Exception as exc:
        _LOGGER.exception("Extraction pipeline failed: %s", exc)
        sys.stderr.write(f"ERROR: extraction pipeline failed: {type(exc).__name__}: {exc}\n")
        return 1

    _print_summary(summary)
    _LOGGER.info("Extraction pipeline summary", extra=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
