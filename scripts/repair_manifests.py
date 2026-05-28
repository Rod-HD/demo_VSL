"""Repair manifest rows for known bad videos and local QIPEDC mirrors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vsl.common.manifests import compute_manifest_hash, read_parquet, write_parquet  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.ingestion.manifest_repair import (  # noqa: E402
    build_qipedc_video_index,
    canonicalize_local_qipedc_mirrors,
    drop_invalid_video_rows,
    drop_repaired_video_path_duplicates,
    load_failed_sample_ids,
    reassign_trainable_labels,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repair_manifests.py",
        description=(
            "Canonicalize local videos that are exact QIPEDC mirrors, drop "
            "duplicate video rows, and remove known invalid video samples."
        ),
    )
    parser.add_argument(
        "--external-manifest",
        default="data/manifests/external_merged.parquet",
        help="External merged manifest to remove invalid external videos from.",
    )
    parser.add_argument(
        "--final-manifest",
        default="data/manifests/final_merged.parquet",
        help="Full audit manifest to repair.",
    )
    parser.add_argument(
        "--trainable-manifest",
        default="data/manifests/final_trainable.parquet",
        help="Trainable manifest to repair.",
    )
    parser.add_argument(
        "--final-hash",
        default="data/manifests/final_merged.hash.txt",
        help="Sidecar hash for the repaired final manifest.",
    )
    parser.add_argument(
        "--qipedc-root",
        default="external/qipedc",
        help="Root containing QIPEDC videos.",
    )
    parser.add_argument(
        "--failure-report",
        default="data/reports/extraction_failures.csv",
        help="CSV of extraction failures whose sample_id values should be removed.",
    )
    parser.add_argument(
        "--reports-root",
        default="data/reports",
        help="Directory for repair reports.",
    )
    parser.add_argument(
        "--min-samples-per-class",
        type=int,
        default=30,
        help="Minimum real trainable sample count after repairs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute repairs and reports without overwriting manifests.",
    )
    return parser


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _write_csv(df: pd.DataFrame, path: Path, *, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _repair_df(
    df: pd.DataFrame,
    *,
    qipedc_index: dict[tuple[int, str], list[Path]] | None,
    failed_sample_ids: set[str],
    canonicalize_local_mirrors: bool,
    drop_video_path_duplicates: bool,
    reassign_labels: bool,
    min_samples_per_class: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    reports: dict[str, pd.DataFrame] = {}
    current = df.copy()

    if canonicalize_local_mirrors:
        if qipedc_index is None:
            raise ValueError("qipedc_index is required for local mirror canonicalization")
        current, reports["local_qipedc_mirror"] = canonicalize_local_qipedc_mirrors(
            current,
            qipedc_index,
        )

    if drop_video_path_duplicates:
        current, reports["video_content_dedup"] = drop_repaired_video_path_duplicates(current)

    current, reports["invalid_video"] = drop_invalid_video_rows(
        current,
        failed_sample_ids=failed_sample_ids,
    )

    if reassign_labels:
        current, reports["below_min_after_repair"] = reassign_trainable_labels(
            current,
            min_samples_per_class=min_samples_per_class,
        )

    return current.reset_index(drop=True), reports


def _combine_reports(
    all_reports: dict[str, dict[str, pd.DataFrame]],
    key: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for manifest_name, reports in all_reports.items():
        report = reports.get(key)
        if report is None or report.empty:
            continue
        report = report.copy()
        report.insert(0, "manifest", manifest_name)
        frames.append(report)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def repair_manifests(args: argparse.Namespace) -> dict[str, Any]:
    external_manifest = _resolve_path(args.external_manifest)
    final_manifest = _resolve_path(args.final_manifest)
    trainable_manifest = _resolve_path(args.trainable_manifest)
    final_hash_path = _resolve_path(args.final_hash)
    qipedc_root = _resolve_path(args.qipedc_root)
    failure_report = _resolve_path(args.failure_report)
    reports_root = _resolve_path(args.reports_root)

    failed_sample_ids = load_failed_sample_ids(failure_report)
    qipedc_index = build_qipedc_video_index(qipedc_root)

    external_df = read_parquet(external_manifest)
    final_df = read_parquet(final_manifest)
    trainable_df = read_parquet(trainable_manifest)

    repaired: dict[str, pd.DataFrame] = {}
    reports: dict[str, dict[str, pd.DataFrame]] = {}

    repaired["external_merged"], reports["external_merged"] = _repair_df(
        external_df,
        qipedc_index=None,
        failed_sample_ids=failed_sample_ids,
        canonicalize_local_mirrors=False,
        drop_video_path_duplicates=False,
        reassign_labels=False,
        min_samples_per_class=args.min_samples_per_class,
    )
    repaired["final_merged"], reports["final_merged"] = _repair_df(
        final_df,
        qipedc_index=qipedc_index,
        failed_sample_ids=failed_sample_ids,
        canonicalize_local_mirrors=True,
        drop_video_path_duplicates=True,
        reassign_labels=False,
        min_samples_per_class=args.min_samples_per_class,
    )
    repaired["final_trainable"], reports["final_trainable"] = _repair_df(
        trainable_df,
        qipedc_index=qipedc_index,
        failed_sample_ids=failed_sample_ids,
        canonicalize_local_mirrors=True,
        drop_video_path_duplicates=True,
        reassign_labels=True,
        min_samples_per_class=args.min_samples_per_class,
    )

    output_paths = {
        "external_merged": external_manifest,
        "final_merged": final_manifest,
        "final_trainable": trainable_manifest,
    }

    if not args.dry_run:
        write_parquet(repaired["external_merged"], external_manifest)
        write_parquet(repaired["final_merged"], final_manifest)
        write_parquet(repaired["final_trainable"], trainable_manifest)
        final_hash = compute_manifest_hash(repaired["final_merged"], sort_by=["external_id"])
        final_hash_path.write_text(final_hash + "\n", encoding="utf-8")
    else:
        final_hash = compute_manifest_hash(repaired["final_merged"], sort_by=["external_id"])

    local_mirror_report = _combine_reports(reports, "local_qipedc_mirror")
    dedup_report = _combine_reports(reports, "video_content_dedup")
    invalid_report = _combine_reports(reports, "invalid_video")
    below_min_report = _combine_reports(reports, "below_min_after_repair")

    report_paths = {
        "local_qipedc_mirror": reports_root / "local_qipedc_mirror_repair.csv",
        "video_content_dedup": reports_root / "video_content_dedup_repair.csv",
        "invalid_video": reports_root / "invalid_video_repair.csv",
        "below_min_after_repair": reports_root / "below_min_after_repair.csv",
    }
    _write_csv(local_mirror_report, report_paths["local_qipedc_mirror"], dry_run=args.dry_run)
    _write_csv(dedup_report, report_paths["video_content_dedup"], dry_run=args.dry_run)
    _write_csv(invalid_report, report_paths["invalid_video"], dry_run=args.dry_run)
    _write_csv(below_min_report, report_paths["below_min_after_repair"], dry_run=args.dry_run)

    summary: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "qipedc_indexed_videos": sum(len(v) for v in qipedc_index.values()),
        "failed_sample_ids": sorted(failed_sample_ids),
        "final_manifest_hash": final_hash,
        "manifests": {},
        "reports": {key: str(path) for key, path in report_paths.items()},
    }
    for name, before in [
        ("external_merged", external_df),
        ("final_merged", final_df),
        ("final_trainable", trainable_df),
    ]:
        after = repaired[name]
        summary["manifests"][name] = {
            "path": str(output_paths[name]),
            "rows_before": int(len(before)),
            "rows_after": int(len(after)),
            "rows_removed": int(len(before) - len(after)),
            "classes_after": (
                int(after["label_normalized"].nunique())
                if "label_normalized" in after.columns and name == "final_trainable"
                else None
            ),
        }
    summary["report_rows"] = {
        "local_qipedc_mirror": int(len(local_mirror_report)),
        "video_content_dedup": int(len(dedup_report)),
        "invalid_video": int(len(invalid_report)),
        "below_min_after_repair": int(len(below_min_report)),
    }

    if not args.dry_run:
        summary_path = reports_root / "manifest_repair_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        summary["summary_path"] = str(summary_path)

    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 60)
    print("Manifest repair summary")
    print("-" * 60)
    print(f"  dry_run             : {summary['dry_run']}")
    print(f"  qipedc_indexed      : {summary['qipedc_indexed_videos']}")
    print(f"  failed_sample_ids   : {len(summary['failed_sample_ids'])}")
    for name, info in summary["manifests"].items():
        print(
            f"  {name:16}: {info['rows_before']} -> {info['rows_after']} "
            f"(removed {info['rows_removed']})"
        )
        if info.get("classes_after") is not None:
            print(f"    classes_after     : {info['classes_after']}")
    print("  report_rows:")
    for name, count in summary["report_rows"].items():
        print(f"    - {name}: {count}")
    if summary.get("summary_path"):
        print(f"  summary_path        : {summary['summary_path']}")
    print("=" * 60)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = repair_manifests(args)
    except Exception as exc:
        sys.stderr.write(
            f"ERROR: repair_manifests failed: {type(exc).__name__}: {exc}\n"
        )
        return 1
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
