"""Repair helpers for already-built ingestion manifests.

The ingestion pipeline is intentionally reproducible, but late data audits can
discover facts that were unavailable during the first merge: for example a
local source folder may turn out to be a mirror of QIPEDC, or extraction may
prove that a video file is corrupt. This module applies those repairs
deterministically and emits audit rows for every changed sample.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".m4v"}
)
QIPEDC_SIGNER_ID = "qipedc_unknown"
LOCAL_QIPEDC_ACTION = "canonicalized_local_qipedc_mirror"
CONTENT_DUP_ACTION = "dropped_duplicate_video_content"
INVALID_ACTION = "dropped_invalid_video"

_HASH_CHUNK_BYTES = 1 << 20


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _text(value: Any) -> str:
    if _is_missing(value):
        return ""
    return str(value)


def _append_action(existing: Any, action: str) -> str:
    current = _text(existing)
    if not current:
        return action
    parts = [part for part in current.split(";") if part]
    if action not in parts:
        parts.append(action)
    return ";".join(parts)


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 hex digest for ``path``."""

    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def video_signature(path: Path) -> tuple[int, str]:
    """Return ``(size_bytes, sha256)`` for a video file."""

    return path.stat().st_size, sha256_file(path)


def build_qipedc_video_index(qipedc_root: Path) -> dict[tuple[int, str], list[Path]]:
    """Index QIPEDC videos by exact content signature."""

    root = Path(qipedc_root)
    index: dict[tuple[int, str], list[Path]] = {}
    if not root.exists():
        return index
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        signature = video_signature(path)
        index.setdefault(signature, []).append(path)
    return index


def _choose_qipedc_path(paths: Iterable[Path]) -> Path:
    """Pick a stable canonical QIPEDC path from exact-content matches."""

    ordered = sorted(Path(p) for p in paths)
    for path in ordered:
        normalized = path.as_posix()
        if "/Dataset/Videos/" in normalized or "\\Dataset\\Videos\\" in str(path):
            return path
    return ordered[0]


def _ensure_repair_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    defaults = {
        "repair_actions": "",
        "source_dataset_before_repair": "",
        "video_path_before_repair": "",
        "signer_id_before_repair": "",
        "qipedc_mirror_video_path": "",
        "qipedc_mirror_sha256": "",
    }
    for column, default in defaults.items():
        if column not in out.columns:
            out[column] = default
    return out


def canonicalize_local_qipedc_mirrors(
    df: pd.DataFrame,
    qipedc_index: dict[tuple[int, str], list[Path]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point local mirror rows at their exact QIPEDC video counterpart.

    The sample id is intentionally preserved so already-extracted keypoint
    caches remain usable. Provenance is recorded in repair columns.
    """

    out = _ensure_repair_columns(df)
    report_rows: list[dict[str, Any]] = []
    if "source_dataset" not in out.columns or "video_path" not in out.columns:
        return out, pd.DataFrame(report_rows)

    local_mask = out["source_dataset"].astype(str).eq("local")
    for idx, row in out.loc[local_mask].iterrows():
        video_path_text = _text(row.get("video_path"))
        if not video_path_text:
            continue
        video_path = Path(video_path_text)
        if not video_path.is_file():
            continue
        signature = video_signature(video_path)
        matches = qipedc_index.get(signature)
        if not matches:
            continue
        qipedc_path = _choose_qipedc_path(matches)
        qipedc_path_text = str(qipedc_path)

        out.at[idx, "source_dataset_before_repair"] = _text(row.get("source_dataset"))
        out.at[idx, "video_path_before_repair"] = video_path_text
        out.at[idx, "signer_id_before_repair"] = _text(row.get("signer_id"))
        out.at[idx, "source_dataset"] = "qipedc"
        out.at[idx, "video_path"] = qipedc_path_text
        if "signer_id" in out.columns:
            out.at[idx, "signer_id"] = QIPEDC_SIGNER_ID
        out.at[idx, "qipedc_mirror_video_path"] = qipedc_path_text
        out.at[idx, "qipedc_mirror_sha256"] = signature[1]
        out.at[idx, "repair_actions"] = _append_action(
            row.get("repair_actions"), LOCAL_QIPEDC_ACTION
        )

        report_rows.append(
            {
                "sample_id": _text(row.get("sample_id")),
                "label_normalized": _text(
                    row.get("label_normalized", row.get("mapped_label", row.get("label", "")))
                ),
                "original_video_path": video_path_text,
                "qipedc_video_path": qipedc_path_text,
                "size_bytes": signature[0],
                "sha256": signature[1],
                "action": LOCAL_QIPEDC_ACTION,
            }
        )

    return out, pd.DataFrame(report_rows)


def drop_repaired_video_path_duplicates(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop duplicate rows created by local->QIPEDC canonicalization.

    Only groups containing at least one repaired local mirror are touched.
    Original QIPEDC rows win over repaired local rows.
    """

    if "video_path" not in df.columns:
        return df.copy(), pd.DataFrame()

    out = df.copy()
    work = out.reset_index().rename(columns={"index": "_original_index"})
    work["_video_path_text"] = work["video_path"].map(_text)
    if "repair_actions" in work.columns:
        repair_actions = work["repair_actions"].astype(str)
    else:
        repair_actions = pd.Series([""] * len(work), index=work.index)
    work["_is_repaired_local_mirror"] = repair_actions.str.contains(
        LOCAL_QIPEDC_ACTION,
        regex=False,
        na=False,
    )

    drop_indices: set[int] = set()
    report_rows: list[dict[str, Any]] = []
    for video_path, group in work[work["_video_path_text"] != ""].groupby("_video_path_text"):
        if len(group) < 2 or not bool(group["_is_repaired_local_mirror"].any()):
            continue

        ranked = group.copy()
        ranked["_prefer"] = ranked["_is_repaired_local_mirror"].map(lambda x: 1 if x else 0)
        ranked = ranked.sort_values(
            by=["_prefer", "sample_id" if "sample_id" in ranked.columns else "_original_index"],
            kind="mergesort",
        )
        keep = ranked.iloc[0]
        for _, row in ranked.iloc[1:].iterrows():
            original_idx = int(row["_original_index"])
            drop_indices.add(original_idx)
            report_rows.append(
                {
                    "dropped_sample_id": _text(row.get("sample_id")),
                    "kept_sample_id": _text(keep.get("sample_id")),
                    "label_normalized": _text(
                        row.get(
                            "label_normalized",
                            row.get("mapped_label", row.get("label", "")),
                        )
                    ),
                    "video_path": video_path,
                    "action": CONTENT_DUP_ACTION,
                }
            )

    if not drop_indices:
        return out, pd.DataFrame(report_rows)
    kept = out.drop(index=sorted(drop_indices)).reset_index(drop=True)
    return kept, pd.DataFrame(report_rows)


def load_failed_sample_ids(failure_report_path: Path | None) -> set[str]:
    """Load sample ids from ``extraction_failures.csv`` if present."""

    if failure_report_path is None or not Path(failure_report_path).is_file():
        return set()
    failures = pd.read_csv(failure_report_path)
    if failures.empty or "sample_id" not in failures.columns:
        return set()
    return set(failures["sample_id"].dropna().astype(str))


def drop_invalid_video_rows(
    df: pd.DataFrame,
    *,
    failed_sample_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove missing or known-corrupt video rows from a manifest."""

    failed = failed_sample_ids or set()
    report_rows: list[dict[str, Any]] = []
    drop_indices: list[int] = []
    for idx, row in df.reset_index(drop=True).iterrows():
        modality = _text(row.get("modality", "video")) or "video"
        if modality != "video":
            continue
        sample_id = _text(row.get("sample_id", row.get("external_id", "")))
        video_path_text = _text(row.get("video_path"))
        reasons: list[str] = []
        if not video_path_text:
            reasons.append("missing_video_path")
        elif not Path(video_path_text).is_file():
            reasons.append("missing_video_file")
        if sample_id in failed:
            reasons.append("extraction_failure")
        if not reasons:
            continue
        drop_indices.append(idx)
        report_rows.append(
            {
                "sample_id": sample_id,
                "source_dataset": _text(row.get("source_dataset")),
                "label_normalized": _text(
                    row.get("label_normalized", row.get("mapped_label", row.get("label", "")))
                ),
                "video_path": video_path_text,
                "reason": ";".join(reasons),
                "action": INVALID_ACTION,
            }
        )

    if not drop_indices:
        return df.copy(), pd.DataFrame(report_rows)
    kept = df.drop(index=drop_indices).reset_index(drop=True)
    return kept, pd.DataFrame(report_rows)


def reassign_trainable_labels(
    df: pd.DataFrame,
    *,
    min_samples_per_class: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prune labels that fell below threshold and reassign class ids."""

    if "label_normalized" not in df.columns:
        raise ValueError("trainable manifest must contain 'label_normalized'")
    out = df.copy()
    labels = out["label_normalized"].astype(str)
    counts = labels.value_counts().sort_index()
    eligible = sorted(label for label, count in counts.items() if int(count) >= min_samples_per_class)
    eligible_set = set(eligible)

    dropped_rows = []
    below = set(counts.index) - eligible_set
    if below:
        for _, row in out[labels.isin(below)].iterrows():
            dropped_rows.append(
                {
                    "sample_id": _text(row.get("sample_id")),
                    "source_dataset": _text(row.get("source_dataset")),
                    "label_normalized": _text(row.get("label_normalized")),
                    "video_path": _text(row.get("video_path")),
                    "reason": "below_min_samples_after_repair",
                    "action": "dropped_below_min_samples_after_repair",
                }
            )
        out = out.loc[~labels.isin(below)].reset_index(drop=True)

    label_to_idx = {label: idx for idx, label in enumerate(eligible)}
    out["label_class_idx"] = out["label_normalized"].map(label_to_idx).astype("int32")
    return out, pd.DataFrame(dropped_rows)


__all__ = [
    "CONTENT_DUP_ACTION",
    "INVALID_ACTION",
    "LOCAL_QIPEDC_ACTION",
    "QIPEDC_SIGNER_ID",
    "build_qipedc_video_index",
    "canonicalize_local_qipedc_mirrors",
    "drop_invalid_video_rows",
    "drop_repaired_video_path_duplicates",
    "load_failed_sample_ids",
    "reassign_trainable_labels",
    "sha256_file",
    "video_signature",
]
