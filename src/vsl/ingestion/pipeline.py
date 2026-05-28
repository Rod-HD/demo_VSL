"""Merged manifest pipeline for the External Ingestion Pipeline.

Implements task 3.9 (Phase 2 - External Dataset Integration). Drives a list
of :class:`vsl.ingestion.adapters.base.ExternalAdapter` instances, applies
the alias-table mapping (Requirement 2.2 / 2.3), deduplicates across
sources via :func:`vsl.ingestion.dedup.cross_source_dedup` (Requirement
2.4), and emits the external + final merged Parquet manifests plus
per-source JSON reports (Requirements 2.5, 2.6).

Outputs (relative to ``out_root``)
----------------------------------

* ``manifests/external_merged.parquet`` - canonical (post-dedup) external
  rows in the merged-manifest column schema (Data Models §"External
  Merged Manifest").
* ``manifests/final_merged.parquet`` - union of the external manifest with
  the local ``nam_546_local.parquet`` manifest. A sidecar
  ``manifests/final_merged.hash.txt`` carries the ``xxh3_64`` digest of the
  finalised frame (sort by ``external_id``).
* ``reports/ingestion_{source}.json`` - per-adapter ingestion report
  recording the source URL + access date, the collected/mapped/dropped
  counts, the unmapped-label policy, and the per-label drop tallies.
* ``reports/cross_source_dedup_log.parquet`` - rows that lost the
  canonical-selection vote during cross-source dedup, with the
  ``dedup_reason`` column produced by
  :func:`vsl.ingestion.dedup.cross_source_dedup`.

Public API
----------

:func:`run_ingestion_pipeline` is the single entry point. The function is
deterministic: re-running with the same adapters, alias table, local
manifest, and on-disk media files yields byte-identical Parquet outputs and
identical manifest hashes (Requirement 5.5 reproducibility carried through
to Phase 2).

Validates: Requirements 2.3, 2.5, 2.6.
Design: Component 2 External Ingestion Pipeline, Data Models.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Literal

import pandas as pd

from vsl.common.manifests import compute_manifest_hash, read_parquet, write_parquet
from vsl.curation.normalize import normalize_label
from vsl.ingestion.adapters.base import ExternalAdapter, ExternalSample
from vsl.ingestion.alias_table import (
    DEFAULT_UNMAPPED_POLICY,
    VALID_UNMAPPED_POLICIES,
    AliasTable,
    UnmappedPolicy,
    load_alias_table,
)
from vsl.ingestion.dedup import (
    DEFAULT_MOD_TIME_BUCKET_SECONDS,
    DEFAULT_SIMILARITY_THRESHOLD,
    cross_source_dedup,
)

__all__ = [
    "EXTERNAL_MANIFEST_COLUMNS",
    "EXTERNAL_MANIFEST_FILENAME",
    "FINAL_MANIFEST_FILENAME",
    "TRAINABLE_MANIFEST_FILENAME",
    "FINAL_MANIFEST_HASH_FILENAME",
    "EXCLUDED_CLASSES_REPORT_FILENAME",
    "DEDUP_LOG_FILENAME",
    "REPORT_FILENAME_TEMPLATE",
    "DEFAULT_MOD_TIME_FALLBACK",
    "select_trainable_classes",
    "run_ingestion_pipeline",
]


_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema and filename constants
# ---------------------------------------------------------------------------


#: Canonical column order for ``external_merged.parquet``. Mirrors the
#: tasks.md task 3.9 contract; the union with the local manifest in
#: :func:`run_ingestion_pipeline` extends this with whatever extra columns
#: the local frame carries (``sample_id``, ``label_class_idx``, ...).
EXTERNAL_MANIFEST_COLUMNS: tuple[str, ...] = (
    "external_id",
    "source_dataset",
    "original_label",
    "mapped_label",
    "signer_id",
    "modality",
    "video_path",
    "keypoint_path",
    "keypoint_schema",
    "keypoint_dim",
    "mod_time",
)

#: Per-source report filename template; ``{source}`` is replaced with the
#: adapter's ``name`` attribute.
REPORT_FILENAME_TEMPLATE: str = "ingestion_{source}.json"

EXTERNAL_MANIFEST_FILENAME: str = "external_merged.parquet"
FINAL_MANIFEST_FILENAME: str = "final_merged.parquet"
TRAINABLE_MANIFEST_FILENAME: str = "final_trainable.parquet"
FINAL_MANIFEST_HASH_FILENAME: str = "final_merged.hash.txt"
EXCLUDED_CLASSES_REPORT_FILENAME: str = "trainable_excluded_classes.csv"
DEDUP_LOG_FILENAME: str = "cross_source_dedup_log.parquet"

#: Substituted for ``mod_time`` when the source media file is absent and
#: we need a numeric value for :func:`cross_source_dedup` to bucket on. The
#: manifest itself preserves ``None`` (Parquet ``NaN``) in this case; the
#: fallback only enters the dedup pass.
DEFAULT_MOD_TIME_FALLBACK: float = 0.0
_SAFE_SAMPLE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _path_to_str(value: Path | str | None) -> str | None:
    """Convert a path-like value to a stable string or ``None``.

    Pandas + Parquet round-trip strings cleanly; raw ``Path`` objects land
    in object columns and serialize their ``str()`` form via ``to_csv``
    (used by :func:`compute_manifest_hash`), which is platform-dependent on
    Windows. Coercing here makes both writes and the hash computation
    deterministic.
    """
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _external_sample_id(source_dataset: Any, external_id: Any) -> str:
    """Build a stable downstream sample key for external manifest rows."""
    source = _SAFE_SAMPLE_ID.sub("_", str(source_dataset).strip() or "external")
    external = _SAFE_SAMPLE_ID.sub("_", str(external_id).strip())
    if not external:
        raise ValueError("external_id must be non-empty when synthesizing sample_id")
    return f"{source}__{external}"


def _keypoint_dim_to_storage(value: int | tuple[int, int] | None) -> Any:
    """Coerce ``ExternalSample.keypoint_dim`` to a Parquet/hash-stable form.

    The merged-manifest schema records ``D`` as a single int, but adapters
    may carry a richer ``(K, D)`` tuple (see :class:`ExternalSample`). We
    store the value verbatim - tuples become two-item lists in the Parquet
    object column - so downstream consumers can inspect both the keypoint
    count and the coordinate dimensionality without losing information.
    """
    if value is None:
        return None
    if isinstance(value, tuple):
        return [int(value[0]), int(value[1])]
    return int(value)


def _resolve_mod_time(sample: ExternalSample) -> float | None:
    """Return the POSIX mtime of the sample's video or keypoint file, or ``None``.

    Per task 3.9: ``mod_time`` is read from ``video_path`` if set, otherwise
    ``keypoint_path``; ``None`` when neither file is present on disk. The
    dedup pass substitutes :data:`DEFAULT_MOD_TIME_FALLBACK` for ``None``
    so all such rows fall into the same bucket without crashing the dedup
    bucketing.
    """
    candidate = sample.video_path if sample.video_path is not None else sample.keypoint_path
    if candidate is None:
        return None
    candidate_path = Path(candidate)
    try:
        if candidate_path.is_file():
            return float(os.path.getmtime(candidate_path))
    except OSError:
        return None
    return None


def _resolve_alias_table(
    alias_table_path: Path | str | None,
) -> AliasTable:
    """Load the alias table from ``alias_table_path`` or return an empty table.

    Passing ``None`` (or a path that does not exist) yields an empty
    :class:`AliasTable` with the default ``drop`` policy. The caller-supplied
    ``unmapped_policy`` overrides whatever the YAML records anyway, so the
    empty-table fallback only affects label lookup.
    """
    if alias_table_path is None:
        return AliasTable()
    path = Path(alias_table_path)
    if not path.exists():
        _LOGGER.warning(
            "alias table %s does not exist; using empty table (every external "
            "label will be treated as unmapped)",
            path,
        )
        return AliasTable()
    return load_alias_table(path)


def _validate_unmapped_policy(policy: str) -> UnmappedPolicy:
    if policy not in VALID_UNMAPPED_POLICIES:
        raise ValueError(
            f"unmapped_policy must be one of {sorted(VALID_UNMAPPED_POLICIES)!r}, "
            f"got {policy!r}"
        )
    return policy  # type: ignore[return-value]


def _empty_external_frame() -> pd.DataFrame:
    """Return a zero-row DataFrame with the canonical external-manifest columns.

    Keeps ``compute_manifest_hash(sort_by=["external_id"])`` working even
    when no adapters were configured (task 3.9 edge case: ``adapters=[]``
    must produce an empty manifest, not an error).
    """
    return pd.DataFrame({col: pd.Series(dtype="object") for col in EXTERNAL_MANIFEST_COLUMNS})


# ---------------------------------------------------------------------------
# Per-adapter processing
# ---------------------------------------------------------------------------


def _stage_and_collect(
    adapter: ExternalAdapter,
    staging_dir: Path,
) -> list[ExternalSample]:
    """Stage ``adapter`` and materialize its samples list.

    Wrapping the stage + iter_samples sequence here keeps the caller free
    of the staging-directory bookkeeping and lets us log a single
    "collected N samples" diagnostic per source.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("ingestion: staging %s -> %s", adapter.name, staging_dir)
    adapter.stage(staging_dir)
    samples = list(adapter.iter_samples())
    _LOGGER.info(
        "ingestion: %s collected %d sample(s) from staged copy",
        adapter.name,
        len(samples),
    )
    return samples


def _map_samples(
    samples: Iterable[ExternalSample],
    alias_table: AliasTable,
    *,
    source_dataset: str,
    unmapped_policy: UnmappedPolicy,
    target_vocabulary: set[str] | None = None,
    map_unmapped_to_normalized: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    """Apply the alias-table mapping and split mapped / unmapped samples.

    Returns
    -------
    tuple
        ``(mapped_rows, unmapped_rows, dropped_label_counts)``. The two row
        lists are dicts in the :data:`EXTERNAL_MANIFEST_COLUMNS` schema.
        ``dropped_label_counts`` keys are the **normalized** original
        labels so the per-label tally is stable under mixed-case /
        whitespace input variants.
    """
    mapped_rows: list[dict[str, Any]] = []
    unmapped_rows: list[dict[str, Any]] = []
    dropped_label_counts: Counter[str] = Counter()

    for sample in samples:
        # Adapters may pre-populate ``mapped_label`` (e.g. a Phase-2.5 source
        # that ships its own canonical strings). When absent we always defer
        # to the alias table so the policy decision happens in one place.
        mapped = sample.mapped_label
        if mapped is None:
            mapped = alias_table.lookup(sample.original_label)
        if mapped is None and target_vocabulary is not None:
            normalized_original = normalize_label(sample.original_label)
            if normalized_original in target_vocabulary:
                mapped = normalized_original
        if mapped is None and map_unmapped_to_normalized:
            mapped = normalize_label(sample.original_label)

        row: dict[str, Any] = {
            "external_id": sample.external_id,
            "source_dataset": source_dataset,
            "original_label": sample.original_label,
            "mapped_label": mapped,
            "signer_id": sample.signer_id,
            "modality": sample.modality,
            "video_path": _path_to_str(sample.video_path),
            "keypoint_path": _path_to_str(sample.keypoint_path),
            "keypoint_schema": sample.keypoint_schema,
            "keypoint_dim": _keypoint_dim_to_storage(sample.keypoint_dim),
            "mod_time": _resolve_mod_time(sample),
        }

        if mapped is None:
            normalized = normalize_label(sample.original_label)
            dropped_label_counts[normalized] += 1
            unmapped_rows.append(row)
        else:
            mapped_rows.append(row)

    # Both ``drop`` and ``quarantine`` exclude the unmapped rows from the
    # merged manifest (Requirement 2.3); they only differ in the JSON
    # report's recorded policy. The pipeline therefore returns both lists
    # but the caller only feeds ``mapped_rows`` into the dedup pass.
    _ = unmapped_policy  # documented for clarity; behaviour is unified above
    return mapped_rows, unmapped_rows, dropped_label_counts


def _build_report(
    *,
    adapter: ExternalAdapter,
    n_collected: int,
    n_mapped: int,
    n_dropped: int,
    mapping_policy: UnmappedPolicy,
    dropped_label_counts: Counter[str],
) -> dict[str, Any]:
    """Compose the per-source ingestion report payload.

    Field names match the tasks.md task 3.9 contract verbatim so a
    downstream consumer can rely on a stable JSON schema across runs.
    """
    return {
        "name": adapter.name,
        "source_url": adapter.source_url,
        "access_date": adapter.access_date,
        "n_samples_collected": int(n_collected),
        "n_samples_mapped": int(n_mapped),
        "n_samples_dropped": int(n_dropped),
        "mapping_policy": mapping_policy,
        # ``dict`` keeps insertion order, which we deliberately sort
        # alphabetically so two runs with identical label tallies write
        # byte-identical JSON.
        "dropped_label_counts": dict(sorted(dropped_label_counts.items())),
    }


def _write_report(report: dict[str, Any], path: Path) -> None:
    """Atomically write the per-source report JSON.

    ``ensure_ascii=False`` so the dropped-label counter keys keep their
    Vietnamese diacritics; ``indent=2`` for human-readability; ``sort_keys``
    so the on-disk byte order is independent of the in-memory dict order.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Cross-source dedup
# ---------------------------------------------------------------------------


def _prepare_dedup_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Augment the mapped rows with the fields :func:`cross_source_dedup` needs.

    The dedup function keys on ``label_normalized`` (the canonical label,
    here :data:`mapped_label`) and requires a numeric ``mod_time``. We
    substitute :data:`DEFAULT_MOD_TIME_FALLBACK` for ``None``/``NaN`` so
    rows whose source file is absent on disk still participate in the
    dedup pass (they will only merge if every other field also matches,
    which is the desired behaviour).
    """
    prepared: list[dict[str, Any]] = []
    for row in rows:
        clone = dict(row)
        clone["label_normalized"] = clone.get("mapped_label", "") or ""
        mod_time = clone.get("mod_time")
        if mod_time is None or (isinstance(mod_time, float) and math.isnan(mod_time)):
            clone["mod_time"] = DEFAULT_MOD_TIME_FALLBACK
        prepared.append(clone)
    return prepared


def _dedup_external_rows(
    rows: list[dict[str, Any]],
    *,
    similarity_threshold: int,
    mod_time_bucket_seconds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run :func:`cross_source_dedup` and strip the helper columns.

    Returns ``(kept_rows, dedup_log_rows)`` in :data:`EXTERNAL_MANIFEST_COLUMNS`
    schema (plus ``dedup_reason`` on the log rows).
    """
    if not rows:
        return [], []

    prepared = _prepare_dedup_rows(rows)
    kept_rows, log_rows = cross_source_dedup(
        prepared,
        similarity_threshold=similarity_threshold,
        mod_time_bucket_seconds=mod_time_bucket_seconds,
    )

    def _strip(row: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in row.items() if k != "label_normalized"}
        # Restore the original mod_time (None vs the dedup fallback) so the
        # manifest faithfully records "file missing" without polluting it
        # with the synthetic 0.0 the dedup pass needed.
        if out.get("mod_time") == DEFAULT_MOD_TIME_FALLBACK:
            # We can't tell from the dedup output alone whether the
            # original was 0.0 or None, so consult the input. The original
            # row is matched by ``external_id`` (unique per row).
            for orig in rows:
                if orig.get("external_id") == out.get("external_id"):
                    out["mod_time"] = orig.get("mod_time")
                    break
        return out

    return [_strip(r) for r in kept_rows], [_strip(r) for r in log_rows]


# ---------------------------------------------------------------------------
# Manifest assembly
# ---------------------------------------------------------------------------


def _rows_to_external_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the external-manifest DataFrame from a list of row dicts.

    Empty input produces a zero-row frame with the canonical columns;
    otherwise the columns are reordered to :data:`EXTERNAL_MANIFEST_COLUMNS`
    and any extras (e.g. ``dedup_reason``) are appended after the canonical
    set so downstream consumers see a stable column order.
    """
    if not rows:
        return _empty_external_frame()

    df = pd.DataFrame(rows)
    if "sample_id" not in df.columns:
        df["sample_id"] = [
            _external_sample_id(source, external_id)
            for source, external_id in zip(df["source_dataset"], df["external_id"], strict=False)
        ]
    else:
        missing = df["sample_id"].isna() | (df["sample_id"].astype(str).str.len() == 0)
        df.loc[missing, "sample_id"] = [
            _external_sample_id(source, external_id)
            for source, external_id in zip(
                df.loc[missing, "source_dataset"],
                df.loc[missing, "external_id"],
                strict=False,
            )
        ]
    canonical = [c for c in EXTERNAL_MANIFEST_COLUMNS if c in df.columns]
    extra = [c for c in df.columns if c not in EXTERNAL_MANIFEST_COLUMNS]
    # Make sure every canonical column is present even when it wasn't on
    # the first row (Pandas' DataFrame constructor only includes columns
    # that appeared at least once).
    for col in EXTERNAL_MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = pd.Series([None] * len(df), dtype="object")
            canonical.append(col)
    canonical = [c for c in EXTERNAL_MANIFEST_COLUMNS]  # restore canonical order
    return df[canonical + extra].reset_index(drop=True)


def _build_final_manifest(
    external_df: pd.DataFrame,
    local_manifest_path: Path | None,
) -> pd.DataFrame:
    """Union the external manifest with the local curated manifest.

    The local manifest carries a ``sample_id`` primary key but no
    ``external_id``; we set ``external_id = sample_id`` for local rows so
    the union has a uniform primary key for hashing
    (``sort_by=["external_id"]`` per task 3.9). Missing columns on either
    side become ``NaN`` per pandas' default outer-concat behaviour.
    """
    if local_manifest_path is None:
        return external_df.reset_index(drop=True)

    local_path = Path(local_manifest_path)
    if not local_path.exists():
        _LOGGER.warning(
            "local_manifest_path %s does not exist; final manifest will be the "
            "external manifest only",
            local_path,
        )
        return external_df.reset_index(drop=True)

    local_df = read_parquet(local_path).copy()

    # Synthesize ``external_id`` for local rows. The curated local manifest
    # stores ``sample_id`` of the form ``local__{filename_without_ext}`` which
    # is unique per row, so it's a sound primary key for the unioned hash.
    if "external_id" not in local_df.columns:
        if "sample_id" not in local_df.columns:
            raise ValueError(
                f"local manifest at {local_path} is missing both 'external_id' "
                f"and 'sample_id'; one is required to union with the external "
                f"manifest"
            )
        local_df["external_id"] = local_df["sample_id"].astype(str)

    # Default ``modality`` to ``video`` for local rows so the union frame has
    # the column populated everywhere (the local pipeline only handles video
    # samples; keypoint-only sources are external-only by construction).
    if "modality" not in local_df.columns:
        local_df["modality"] = "video"

    # Pandas concat with sort=False preserves left-to-right column order;
    # missing columns are filled with NaN, which is the desired behaviour
    # for the union manifest.
    final_df = pd.concat([external_df, local_df], ignore_index=True, sort=False)
    return final_df


def _coalesced_training_labels(df: pd.DataFrame) -> pd.Series:
    """Return the canonical label used for per-class trainability filtering."""
    if "mapped_label" in df.columns and "label_normalized" in df.columns:
        labels = df["mapped_label"].combine_first(df["label_normalized"])
    elif "mapped_label" in df.columns:
        labels = df["mapped_label"]
    elif "label_normalized" in df.columns:
        labels = df["label_normalized"]
    elif "label" in df.columns:
        labels = df["label"].map(normalize_label)
    else:
        raise ValueError(
            "manifest must contain one of 'mapped_label', 'label_normalized', or 'label'"
        )
    return labels.astype("string")


def select_trainable_classes(
    final_df: pd.DataFrame,
    *,
    min_samples_per_class: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only classes with at least ``min_samples_per_class`` samples.

    The full merged manifest remains the audit source. This helper derives
    a training manifest from it by counting samples per canonical label,
    dropping labels below the configured threshold, and reassigning
    contiguous ``label_class_idx`` values for the surviving vocabulary.
    """
    if min_samples_per_class < 1:
        raise ValueError(
            f"min_samples_per_class must be >= 1, got {min_samples_per_class}"
        )

    labels = _coalesced_training_labels(final_df)
    counts = labels.value_counts(dropna=True).sort_index()
    eligible_labels = sorted(
        label for label, count in counts.items() if int(count) >= min_samples_per_class
    )
    eligible_set = set(eligible_labels)

    trainable = final_df.loc[labels.isin(eligible_set)].reset_index(drop=True).copy()
    trainable["label_normalized"] = _coalesced_training_labels(trainable).astype(str)
    label_to_idx = {label: idx for idx, label in enumerate(eligible_labels)}
    trainable["label_class_idx"] = (
        trainable["label_normalized"].map(label_to_idx).astype("int32")
    )

    excluded_rows = [
        {
            "label_normalized": str(label),
            "sample_count": int(count),
            "min_samples_per_class": int(min_samples_per_class),
            "excluded_reason": "below_min_samples_per_class",
        }
        for label, count in counts.items()
        if int(count) < min_samples_per_class
    ]
    excluded_report = pd.DataFrame(
        excluded_rows,
        columns=[
            "label_normalized",
            "sample_count",
            "min_samples_per_class",
            "excluded_reason",
        ],
    )
    return trainable, excluded_report


def _load_target_vocabulary(local_manifest_path: Path | None) -> set[str] | None:
    """Return normalized labels from the local manifest, if available."""
    if local_manifest_path is None:
        return None
    local_path = Path(local_manifest_path)
    if not local_path.exists():
        return None
    local_df = read_parquet(local_path)
    if "label_normalized" in local_df.columns:
        return set(local_df["label_normalized"].dropna().astype(str))
    if "label" in local_df.columns:
        return set(local_df["label"].dropna().astype(str).map(normalize_label))
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_ingestion_pipeline(
    adapters: list[ExternalAdapter],
    *,
    alias_table_path: Path,
    out_root: Path,
    staging_root: Path | None = None,
    local_manifest_path: Path | None = None,
    unmapped_policy: Literal["drop", "quarantine"] = DEFAULT_UNMAPPED_POLICY,
    skip_download: bool = False,
    similarity_threshold: int = DEFAULT_SIMILARITY_THRESHOLD,
    mod_time_bucket_seconds: int = DEFAULT_MOD_TIME_BUCKET_SECONDS,
    min_samples_per_class: int | None = None,
    map_unmapped_to_normalized: bool = False,
) -> dict[str, Any]:
    """Drive the External Ingestion Pipeline end-to-end.

    Iterates ``adapters`` (typically one per source), stages each one,
    applies the alias-table mapping with the configured ``unmapped_policy``,
    deduplicates the merged result via
    :func:`vsl.ingestion.dedup.cross_source_dedup`, and writes the external
    + final merged manifests plus per-source JSON reports.

    Parameters
    ----------
    adapters:
        Concrete :class:`ExternalAdapter` instances. The empty list is
        valid and produces a zero-row external manifest (task 3.9 edge case).
    staging_root:
        Optional root directory under which each adapter's per-source
        staging directory is created at ``staging_root/{adapter.name}/``.
        When omitted, adapters are assumed to have already been staged by
        the caller and are read via ``iter_samples()`` directly.
    alias_table_path:
        Path to ``configs/ingestion/alias_table.yaml``. The YAML's own
        unmapped policy is **not** consulted; the ``unmapped_policy``
        argument is the canonical setting for this run.
    out_root:
        Root directory for the pipeline's outputs. Two subdirectories are
        created on demand: ``manifests/`` for the Parquet manifests + hash
        sidecar, and ``reports/`` for the per-source JSON + dedup log.
    local_manifest_path:
        Optional path to ``data/manifests/nam_546_local.parquet``. When
        present, the local curated manifest is unioned with the external
        manifest into ``final_merged.parquet``; when ``None``, the final
        manifest is identical to the external manifest.
    unmapped_policy:
        ``"drop"`` (default) or ``"quarantine"``. Both behaviours exclude
        unmapped samples from the merged manifest (Requirement 2.3); they
        differ only in the per-source JSON report's recorded policy.
    skip_download:
        If true, never call ``adapter.stage()``. This supports CLI dry runs
        that restore pre-staged adapter state before invoking the pipeline.
    similarity_threshold:
        RapidFuzz ``token_set_ratio`` threshold passed through to
        :func:`cross_source_dedup`. Defaults to design value 90.
    mod_time_bucket_seconds:
        Modification-time bucket width for cross-source dedup; defaults to
        one hour per the design.
    map_unmapped_to_normalized:
        When true, labels that do not match the alias table or local source
        vocabulary are kept under their normalized original text. This mode
        lets the trainable vocabulary be selected from all configured
        datasets instead of being constrained to the local/QIPEDC source
        vocabulary.

    Returns
    -------
    dict[str, Any]
        Summary dict with keys ``external_manifest_path``,
        ``final_manifest_path``, ``manifest_hash``, ``per_source_counts``,
        ``dedup_dropped_count``, ``per_source_reports``.

    Raises
    ------
    ValueError
        If ``unmapped_policy`` is not one of ``"drop"`` or ``"quarantine"``,
        or if a pipeline output path escapes the project root (enforced by
        :func:`vsl.common.manifests.write_parquet`).
    """
    policy = _validate_unmapped_policy(str(unmapped_policy))
    alias_table = _resolve_alias_table(alias_table_path)
    target_vocabulary = _load_target_vocabulary(local_manifest_path)

    staging_root_path = Path(staging_root) if staging_root is not None else None
    out_root_path = Path(out_root)
    manifests_root = out_root_path / "manifests"
    reports_root = out_root_path / "reports"
    manifests_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    per_source_counts: dict[str, dict[str, int]] = {}
    per_source_report_paths: dict[str, str] = {}
    all_mapped_rows: list[dict[str, Any]] = []

    for adapter in adapters:
        if staging_root_path is not None and not skip_download:
            samples = _stage_and_collect(adapter, staging_root_path / adapter.name)
        else:
            samples = list(adapter.iter_samples())
            _LOGGER.info(
                "ingestion: %s collected %d sample(s) from existing staged state",
                adapter.name,
                len(samples),
            )
        mapped_rows, unmapped_rows, dropped_label_counts = _map_samples(
            samples,
            alias_table,
            source_dataset=adapter.name,
            unmapped_policy=policy,
            target_vocabulary=target_vocabulary,
            map_unmapped_to_normalized=map_unmapped_to_normalized,
        )

        report = _build_report(
            adapter=adapter,
            n_collected=len(samples),
            n_mapped=len(mapped_rows),
            n_dropped=len(unmapped_rows),
            mapping_policy=policy,
            dropped_label_counts=dropped_label_counts,
        )
        report_path = reports_root / REPORT_FILENAME_TEMPLATE.format(source=adapter.name)
        _write_report(report, report_path)
        per_source_report_paths[adapter.name] = str(report_path)

        per_source_counts[adapter.name] = {
            "collected": len(samples),
            "mapped": len(mapped_rows),
            "dropped": len(unmapped_rows),
        }
        all_mapped_rows.extend(mapped_rows)

        _LOGGER.info(
            "ingestion: %s -> collected=%d mapped=%d dropped=%d (policy=%s)",
            adapter.name,
            len(samples),
            len(mapped_rows),
            len(unmapped_rows),
            policy,
        )

    # ------------------------------------------------------------------
    # Cross-source dedup
    # ------------------------------------------------------------------
    kept_rows, dedup_log_rows = _dedup_external_rows(
        all_mapped_rows,
        similarity_threshold=similarity_threshold,
        mod_time_bucket_seconds=mod_time_bucket_seconds,
    )

    external_df = _rows_to_external_frame(kept_rows)
    external_manifest_path = write_parquet(
        external_df,
        manifests_root / EXTERNAL_MANIFEST_FILENAME,
    )

    # The dedup log is itself a Parquet artifact for downstream auditing.
    # When empty we still write a zero-row file so a consumer can rely on
    # the path existing after a successful run.
    if dedup_log_rows:
        dedup_log_df = pd.DataFrame(dedup_log_rows)
    else:
        dedup_log_df = pd.DataFrame(
            {col: pd.Series(dtype="object") for col in (*EXTERNAL_MANIFEST_COLUMNS, "dedup_reason")}
        )
    dedup_log_path = write_parquet(dedup_log_df, reports_root / DEDUP_LOG_FILENAME)

    # ------------------------------------------------------------------
    # Final merged manifest (union with local)
    # ------------------------------------------------------------------
    final_df = _build_final_manifest(external_df, local_manifest_path)

    # Hash sort key is ``external_id`` per task 3.9. The hash is computed
    # *before* writing so the sidecar is consistent with the bytes we
    # actually persist.
    if "external_id" not in final_df.columns:
        # Defensive: an empty external manifest with no local manifest may
        # still leave the column unset.
        final_df = final_df.assign(external_id=pd.Series(dtype="object"))
    manifest_hash = compute_manifest_hash(final_df, sort_by=["external_id"])

    final_manifest_path = write_parquet(
        final_df,
        manifests_root / FINAL_MANIFEST_FILENAME,
    )
    final_hash_path = manifests_root / FINAL_MANIFEST_HASH_FILENAME
    final_hash_path.write_text(manifest_hash + "\n", encoding="utf-8")

    trainable_manifest_path: Path | None = None
    excluded_report_path: Path | None = None
    trainable_class_count: int | None = None
    trainable_sample_count: int | None = None
    excluded_class_count: int | None = None
    if min_samples_per_class is not None:
        trainable_df, excluded_report = select_trainable_classes(
            final_df,
            min_samples_per_class=int(min_samples_per_class),
        )
        trainable_manifest_path = write_parquet(
            trainable_df,
            manifests_root / TRAINABLE_MANIFEST_FILENAME,
        )
        excluded_report_path = reports_root / EXCLUDED_CLASSES_REPORT_FILENAME
        excluded_report.to_csv(excluded_report_path, index=False, encoding="utf-8-sig")
        trainable_class_count = int(trainable_df["label_normalized"].nunique())
        trainable_sample_count = int(len(trainable_df))
        excluded_class_count = int(len(excluded_report))

    summary: dict[str, Any] = {
        "external_manifest_path": str(external_manifest_path),
        "final_manifest_path": str(final_manifest_path),
        "final_manifest_hash_path": str(final_hash_path),
        "trainable_manifest_path": (
            str(trainable_manifest_path) if trainable_manifest_path is not None else None
        ),
        "excluded_classes_report_path": (
            str(excluded_report_path) if excluded_report_path is not None else None
        ),
        "dedup_log_path": str(dedup_log_path),
        "manifest_hash": manifest_hash,
        "per_source_counts": per_source_counts,
        "per_source_reports": per_source_report_paths,
        "dedup_dropped_count": len(dedup_log_rows),
        "min_samples_per_class": min_samples_per_class,
        "map_unmapped_to_normalized": bool(map_unmapped_to_normalized),
        "trainable_class_count": trainable_class_count,
        "trainable_sample_count": trainable_sample_count,
        "excluded_class_count": excluded_class_count,
    }
    _LOGGER.info(
        "ingestion: pipeline complete; external_rows=%d, final_rows=%d, "
        "dedup_dropped=%d, manifest_hash=%s",
        len(external_df),
        len(final_df),
        len(dedup_log_rows),
        manifest_hash,
    )
    return summary
