"""Build a trainable manifest filtered to successfully extracted keypoints.

This utility is intentionally separate from ``run_extraction.py`` so the
training-ready manifest can be rebuilt without re-running MediaPipe or MMPose.
"""

from __future__ import annotations

import argparse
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
from vsl.extractors.storage import _sanitize_sample_id  # noqa: E402


DEFAULT_BACKENDS = ("mediapipe", "mmpose")
REPORT_COLUMNS = (
    "sample_id",
    "source_dataset",
    "label_normalized",
    "video_path",
    "reason",
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_extracted_manifest.py",
        description="Create a manifest containing only samples with extracted keypoint artifacts.",
    )
    parser.add_argument(
        "--input",
        default="data/manifests/final_trainable.parquet",
        help="Input trainable manifest path.",
    )
    parser.add_argument(
        "--output",
        default="data/manifests/final_trainable_extracted.parquet",
        help="Output filtered manifest path.",
    )
    parser.add_argument(
        "--output-root",
        default="data/keypoints",
        help="Keypoint extraction output root.",
    )
    parser.add_argument(
        "--backend",
        action="append",
        default=None,
        help="Required backend. Can be repeated. Defaults to mediapipe and mmpose.",
    )
    parser.add_argument(
        "--failure-report",
        default="data/reports/extraction_failures.csv",
        help="Extraction failure CSV to exclude from the output manifest.",
    )
    parser.add_argument(
        "--drop-report",
        default="data/reports/final_trainable_extracted_filter_report.csv",
        help="CSV report for samples removed from the extracted manifest.",
    )
    return parser


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _sample_id(row: pd.Series, idx: int) -> str:
    sample_id = row.get("sample_id")
    if pd.isna(sample_id) or not str(sample_id):
        sample_id = row.get("external_id")
    if pd.isna(sample_id) or not str(sample_id):
        sample_id = f"row_{idx:06d}"
    return str(sample_id)


def _load_failed_sample_ids(path: Path, backends: Sequence[str]) -> set[str]:
    if not path.is_file():
        return set()
    failures = pd.read_csv(path)
    if failures.empty:
        return set()
    if "backend" not in failures.columns or "sample_id" not in failures.columns:
        raise ValueError(
            "failure report must contain at least 'backend' and 'sample_id' columns"
        )
    backend_set = set(backends)
    selected = failures[failures["backend"].astype(str).isin(backend_set)]
    return set(selected["sample_id"].astype(str))


def _artifact_paths(output_root: Path, backend: str, sample_id: str) -> tuple[Path, Path]:
    safe_sample_id = _sanitize_sample_id(sample_id)
    backend_dir = assert_under_root(output_root / backend)
    npz_path = assert_under_root(backend_dir / f"{safe_sample_id}.npz")
    meta_path = assert_under_root(backend_dir / f"{safe_sample_id}.meta.json")
    return npz_path, meta_path


def _sort_hash_columns(df: pd.DataFrame) -> list[str] | None:
    for candidate in ("sample_id", "external_id", "video_path"):
        if candidate in df.columns:
            return [candidate]
    return None


def build_extracted_manifest(
    *,
    input_manifest_path: str | Path,
    output_manifest_path: str | Path,
    output_root: str | Path,
    backends: Sequence[str] = DEFAULT_BACKENDS,
    failure_report_path: str | Path | None = None,
    drop_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write a filtered manifest and return a summary dictionary."""

    if not backends:
        raise ValueError("At least one backend is required")
    backend_list = [str(b) for b in backends]
    if any(not b for b in backend_list):
        raise ValueError("Backend names must be non-empty")

    input_path = _resolve_path(input_manifest_path)
    output_path = _resolve_path(output_manifest_path)
    root = _resolve_path(output_root)
    failures_path = _resolve_path(failure_report_path) if failure_report_path else None
    drop_path = _resolve_path(drop_report_path) if drop_report_path else None

    manifest = read_parquet(input_path)
    failed_sample_ids = (
        _load_failed_sample_ids(failures_path, backend_list) if failures_path else set()
    )
    input_hash = compute_manifest_hash(
        manifest,
        sort_by=_sort_hash_columns(manifest),
    )

    kept_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    for idx, row in manifest.reset_index(drop=True).iterrows():
        sample_id = _sample_id(row, idx)
        modality = str(row.get("modality", "video"))
        reasons: list[str] = []

        if modality != "video":
            reasons.append(f"non_video_modality:{modality}")
        if sample_id in failed_sample_ids:
            reasons.append("extraction_failure")

        artifact_columns: dict[str, str] = {}
        for backend in backend_list:
            npz_path, meta_path = _artifact_paths(root, backend, sample_id)
            if not npz_path.is_file():
                reasons.append(f"missing_npz:{backend}")
            if not meta_path.is_file():
                reasons.append(f"missing_meta:{backend}")
            artifact_columns[f"keypoint_{backend}_path"] = str(npz_path)
            artifact_columns[f"keypoint_{backend}_meta_path"] = str(meta_path)

        if reasons:
            dropped_rows.append(
                {
                    "sample_id": sample_id,
                    "source_dataset": row.get("source_dataset", ""),
                    "label_normalized": row.get("label_normalized", row.get("label", "")),
                    "video_path": row.get("video_path", ""),
                    "reason": ";".join(reasons),
                }
            )
            continue

        kept = row.to_dict()
        kept.update(artifact_columns)
        kept["required_keypoint_backends"] = ",".join(backend_list)
        kept["input_manifest_hash"] = input_hash
        kept["extracted_manifest_version"] = "1.0"
        kept_rows.append(kept)

    kept_df = pd.DataFrame(kept_rows)
    if not kept_df.empty:
        kept_df = kept_df.reset_index(drop=True)
    report_df = pd.DataFrame(dropped_rows, columns=REPORT_COLUMNS)

    written_manifest = write_parquet(kept_df, output_path)
    if drop_path:
        drop_path.parent.mkdir(parents=True, exist_ok=True)
        report_df.to_csv(drop_path, index=False, encoding="utf-8")

    output_hash = compute_manifest_hash(
        kept_df,
        sort_by=_sort_hash_columns(kept_df),
    )
    return {
        "input_manifest": str(input_path),
        "output_manifest": str(written_manifest),
        "drop_report": str(drop_path) if drop_path else None,
        "required_backends": backend_list,
        "input_rows": int(len(manifest)),
        "kept_rows": int(len(kept_df)),
        "dropped_rows": int(len(report_df)),
        "input_manifest_hash": input_hash,
        "output_manifest_hash": output_hash,
    }


def _print_summary(summary: dict[str, Any]) -> None:
    print("=" * 60)
    print("Extracted manifest summary")
    print("-" * 60)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("=" * 60)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    backends = tuple(args.backend) if args.backend else DEFAULT_BACKENDS

    try:
        summary = build_extracted_manifest(
            input_manifest_path=args.input,
            output_manifest_path=args.output,
            output_root=args.output_root,
            backends=backends,
            failure_report_path=args.failure_report,
            drop_report_path=args.drop_report,
        )
    except Exception as exc:
        sys.stderr.write(
            f"ERROR: build_extracted_manifest failed: {type(exc).__name__}: {exc}\n"
        )
        return 1

    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
