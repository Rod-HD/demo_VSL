"""CLI driver for the Phase 2 external ingestion pipeline (task 3.10).

Usage
-----
    python scripts/run_ingest.py --config configs/runs/example_ingest.yaml
    python scripts/run_ingest.py --config configs/runs/example_ingest.yaml \\
        --skip-download
    python scripts/run_ingest.py --config configs/runs/example_ingest.yaml \\
        --out-root D:/Duy/LVCF/DACD/model/data \\
        ingestion.unmapped_policy=quarantine

The CLI:

1. Parses ``--config <path>``, ``--skip-download`` (bypass network downloads
   and read pre-staged files from ``staging_dir``), ``--out-root <dir>``
   (override the configured output root), and any number of OmegaConf-style
   dotlist overrides following the convention from design.md
   "Cross-cutting Concerns - Configuration System".
2. Loads the run config via :func:`vsl.common.config.load_run`.
3. Builds the per-run directory ``runs/{run_id}/`` and dumps the resolved
   config there via :func:`vsl.common.config.dump_resolved`.
4. Seeds every supported PRNG via :func:`vsl.common.seeding.seed_all`.
5. Sets up rich-console + JSON-line file logging via
   :func:`vsl.common.logging.setup`.
6. Reads the ``ingestion`` block of the config, instantiates the four
   adapter classes (``MultiVslAdapter``, ``Vsl400Adapter``,
   ``VoyaVslAdapter``, ``QipedcAdapter``) per the listed
   ``adapters: [...]`` entries.
7. Either invokes ``adapter.stage(staging_dir)`` (the default, network-on
   path) or restores ``adapter._staged_path`` from disk when
   ``--skip-download`` is set so the pipeline can read pre-staged files
   without re-downloading.
8. Calls ``vsl.ingestion.pipeline.run_ingestion_pipeline(adapters, ...)``
   to merge per-source manifests into ``data/manifests/external_merged.parquet``
   and ``data/manifests/final_merged.parquet`` (task 3.9). The import is
   guarded so this script is usable even before task 3.9 lands.
9. Prints a one-block summary with adapter names, per-source sample counts,
   and the output Parquet paths (Requirement 2.5 audit trail).
10. Exits non-zero on any failure with a clear diagnostic.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

# Ensure ``import vsl.*`` works when this file is executed directly as a
# script (``python scripts/run_ingest.py``) before the package is
# pip-installed. The repository's ``src/`` directory is the package root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from omegaconf import DictConfig, OmegaConf  # noqa: E402

from vsl.common.config import dump_resolved, load_run  # noqa: E402
from vsl.common.logging import setup as setup_logging  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.common.seeding import seed_all  # noqa: E402
from vsl.ingestion.adapters.base import ExternalAdapter  # noqa: E402
from vsl.ingestion.adapters.multi_vsl import MultiVslAdapter  # noqa: E402
from vsl.ingestion.adapters.qipedc import QipedcAdapter  # noqa: E402
from vsl.ingestion.adapters.voya_vsl import VoyaVslAdapter  # noqa: E402
from vsl.ingestion.adapters.vsl400 import Vsl400Adapter  # noqa: E402

_LOGGER = logging.getLogger("vsl.scripts.run_ingest")

#: Help-text reference to the example config shipped alongside this script.
_EXAMPLE_CONFIG = "configs/runs/example_ingest.yaml"

#: Mapping from the ``name`` field in the YAML adapter list to the concrete
#: adapter class. Centralised here so the script body is a flat dispatch
#: rather than a chain of ``if/elif`` branches.
_ADAPTER_REGISTRY: dict[str, type[ExternalAdapter]] = {
    MultiVslAdapter.name: MultiVslAdapter,
    Vsl400Adapter.name: Vsl400Adapter,
    VoyaVslAdapter.name: VoyaVslAdapter,
    QipedcAdapter.name: QipedcAdapter,
}

#: Constructor kwargs we recognise per adapter. Anything outside this set is
#: rejected so a typo in the YAML surfaces as a clear error rather than a
#: silently-ignored config field.
_ADAPTER_KWARG_WHITELIST: dict[str, frozenset[str]] = {
    MultiVslAdapter.name: frozenset({"hf_repo_id", "git_url"}),
    Vsl400Adapter.name: frozenset({"record_id", "zenodo_api_base"}),
    VoyaVslAdapter.name: frozenset(
        {"repo_id", "split", "keypoint_schema", "target_labels_path"}
    ),
    QipedcAdapter.name: frozenset({"kaggle_executable"}),
}


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for this CLI.

    Aside from the named flags, the parser accepts a free-form list of
    positional ``key=value`` overrides forwarded to OmegaConf, exactly the
    way design.md "Cross-cutting Concerns - Configuration System" describes.
    """
    parser = argparse.ArgumentParser(
        prog="run_ingest.py",
        description=(
            "Phase 2 external ingestion pipeline: drive each external dataset "
            "adapter (Multi-VSL, VSL400, VOYA_VSL, QIPEDC) from a YAML run "
            "config, idempotently stage their data under external/, and merge "
            "their outputs with the local 546-class manifest into "
            "data/manifests/external_merged.parquet and "
            f"data/manifests/final_merged.parquet. See {_EXAMPLE_CONFIG} for "
            "a sample config."
        ),
    )
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help=(
            "Path to the run YAML, typically configs/runs/{run_id}.yaml. "
            "Resolved relative to the project root if not absolute."
        ),
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help=(
            "Bypass adapter.stage() and read pre-staged files from "
            "ingestion.adapters[*].staging_dir directly. Useful for dry runs "
            "and integration tests where staging dirs are pre-populated."
        ),
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=None,
        help=(
            "Override ingestion.out_root from the YAML config. The pipeline "
            "writes data/manifests/ and data/reports/ under this root."
        ),
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help=(
            "Optional OmegaConf dotlist overrides, e.g. "
            "'ingestion.unmapped_policy=quarantine' or "
            "'+ingestion.adapters.0.hf_repo_id=Etdihatthoc/Multi-VSL'."
        ),
    )
    return parser


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _resolve_under_project_root(p: str | Path) -> Path:
    """Resolve ``p`` to an absolute path under :data:`PROJECT_ROOT`.

    Relative paths are anchored at :data:`PROJECT_ROOT` so the ingestion
    YAML can ship friendly relative values like ``external/multi_vsl`` and
    the CLI still asserts the resulting absolute path stays under the
    D-drive root (Requirement 11.6).
    """
    path = Path(p)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


# ---------------------------------------------------------------------------
# Adapter construction
# ---------------------------------------------------------------------------


def _build_adapter(spec: dict[str, Any]) -> tuple[ExternalAdapter, Path]:
    """Instantiate a single adapter from one ``ingestion.adapters[...]`` spec.

    Returns the adapter and its resolved ``staging_dir``.
    """
    name = spec.get("name")
    if not isinstance(name, str) or name not in _ADAPTER_REGISTRY:
        raise ValueError(
            f"ingestion.adapters[*].name must be one of "
            f"{sorted(_ADAPTER_REGISTRY)!r}, got {name!r}"
        )
    staging_dir_raw = spec.get("staging_dir")
    if not isinstance(staging_dir_raw, str) or not staging_dir_raw:
        raise ValueError(
            f"ingestion.adapters[*].staging_dir is required for adapter {name!r}"
        )
    staging_dir = _resolve_under_project_root(staging_dir_raw)

    # Filter the spec down to the kwargs the adapter accepts. ``name`` and
    # ``staging_dir`` are consumed here; everything else is forwarded after
    # validation.
    allowed = _ADAPTER_KWARG_WHITELIST[name]
    kwargs: dict[str, Any] = {}
    for key, value in spec.items():
        if key in {"name", "staging_dir"}:
            continue
        if key not in allowed:
            raise ValueError(
                f"ingestion.adapters[name={name!r}] received unsupported field "
                f"{key!r}; allowed: {sorted(allowed)!r}"
            )
        kwargs[key] = value

    cls = _ADAPTER_REGISTRY[name]
    adapter = cls(**kwargs)
    return adapter, staging_dir


def _restore_pre_staged(adapter: ExternalAdapter, staging_dir: Path) -> None:
    """Wire ``adapter`` to a pre-existing staging directory without staging.

    Used by ``--skip-download``: instead of invoking the adapter's network
    download path, we point ``adapter._staged_path`` at ``staging_dir`` so
    :meth:`iter_samples` can walk the existing files.

    For :class:`VoyaVslAdapter` we additionally need ``_keypoint_dim``;
    we read it from ``staged.json`` (written by a previous real
    ``stage()`` call) when present, otherwise we infer it from the first
    NPZ on disk.
    """
    if not staging_dir.is_dir():
        raise FileNotFoundError(
            f"--skip-download: staging directory {staging_dir} does not exist; "
            "either drop the flag or pre-populate the directory."
        )
    # Every adapter exposes a private ``_staged_path`` attribute populated
    # by stage(). We set it directly here; this is documented behaviour
    # for the dry-run path.
    adapter._staged_path = staging_dir  # type: ignore[attr-defined]

    if isinstance(adapter, VoyaVslAdapter):
        _restore_voya_keypoint_dim(adapter, staging_dir)


def _restore_voya_keypoint_dim(
    adapter: VoyaVslAdapter, staging_dir: Path
) -> None:
    """Populate ``VoyaVslAdapter._keypoint_dim`` from on-disk staging state.

    Tries, in order:

    1. ``staged.json`` written by a previous real ``stage()`` call.
    2. The first ``keypoints/*.npz`` file's array shape.
    3. ``(0, 0)`` placeholder so iter_samples() does not crash; downstream
       consumers will surface a more specific error if they need the real
       shape.
    """
    staged_json = staging_dir / "staged.json"
    if staged_json.is_file():
        try:
            payload = json.loads(staged_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
        dim = payload.get("keypoint_dim")
        if isinstance(dim, (list, tuple)) and len(dim) == 2:
            adapter._keypoint_dim = (int(dim[0]), int(dim[1]))  # type: ignore[attr-defined]
            return

    keypoints_dir = staging_dir / "keypoints"
    if keypoints_dir.is_dir():
        for npz_path in sorted(keypoints_dir.glob("*.npz")):
            try:
                import numpy as np

                with np.load(npz_path) as data:
                    arr = data["keypoints"]
                    adapter._keypoint_dim = (int(arr.shape[1]), int(arr.shape[2]))  # type: ignore[attr-defined]
                    return
            except Exception:
                continue

    adapter._keypoint_dim = (0, 0)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Pipeline driver
# ---------------------------------------------------------------------------


def _run_ingestion(
    cfg: DictConfig,
    *,
    skip_download: bool,
    out_root_override: str | None,
) -> dict[str, Any]:
    """Execute the ingestion pipeline and return a serializable summary.

    Idempotency is provided per-adapter (each adapter's ``stage()`` writes
    a ``staged.json`` and skips already-downloaded chunks). Resumability
    on the merge side is delegated to ``run_ingestion_pipeline`` (task
    3.9).
    """
    ingestion_cfg = OmegaConf.select(cfg, "ingestion")
    if ingestion_cfg is None:
        raise ValueError(
            "Run config is missing the 'ingestion' section; see "
            f"{_EXAMPLE_CONFIG} for a template."
        )

    raw_adapters = OmegaConf.select(ingestion_cfg, "adapters", default=[])
    if not raw_adapters:
        raise ValueError(
            "ingestion.adapters is empty; configure at least one of "
            f"{sorted(_ADAPTER_REGISTRY)!r}."
        )
    # Convert to plain Python so adapter __init__ kwargs are not OmegaConf
    # node objects (some adapters call str() / int() on values).
    adapter_specs = OmegaConf.to_container(raw_adapters, resolve=True)
    if not isinstance(adapter_specs, list):
        raise ValueError(
            f"ingestion.adapters must be a list, got {type(adapter_specs).__name__}"
        )

    # Resolve output root with CLI flag taking precedence over the YAML.
    out_root_raw = out_root_override or OmegaConf.select(
        ingestion_cfg, "out_root", default="data"
    )
    out_root = _resolve_under_project_root(out_root_raw)
    out_root.mkdir(parents=True, exist_ok=True)

    alias_table_path = _resolve_under_project_root(
        OmegaConf.select(
            ingestion_cfg,
            "alias_table_path",
            default="configs/ingestion/alias_table.yaml",
        )
    )
    local_manifest_path = _resolve_under_project_root(
        OmegaConf.select(
            ingestion_cfg,
            "local_manifest_path",
            default="data/manifests/nam_546_local.parquet",
        )
    )
    unmapped_policy = str(
        OmegaConf.select(ingestion_cfg, "unmapped_policy", default="drop")
    )
    min_samples_per_class_raw = OmegaConf.select(
        ingestion_cfg, "min_samples_per_class", default=None
    )
    min_samples_per_class = (
        int(min_samples_per_class_raw)
        if min_samples_per_class_raw is not None
        else None
    )
    map_unmapped_to_normalized = bool(
        OmegaConf.select(ingestion_cfg, "map_unmapped_to_normalized", default=False)
    )

    _LOGGER.info(
        "Ingestion configuration resolved",
        extra={
            "out_root": str(out_root),
            "alias_table_path": str(alias_table_path),
            "local_manifest_path": str(local_manifest_path),
            "unmapped_policy": unmapped_policy,
            "min_samples_per_class": min_samples_per_class,
            "map_unmapped_to_normalized": map_unmapped_to_normalized,
            "skip_download": skip_download,
            "adapter_names": [s.get("name") for s in adapter_specs],
        },
    )

    # ---- Build adapters and stage (or restore) each one ------------------
    adapters: list[ExternalAdapter] = []
    staging_dirs: dict[str, Path] = {}
    for spec in adapter_specs:
        if not isinstance(spec, dict):
            raise ValueError(
                f"ingestion.adapters[*] entries must be mappings, got "
                f"{type(spec).__name__}: {spec!r}"
            )
        adapter, staging_dir = _build_adapter(spec)
        staging_dirs[adapter.name] = staging_dir

        if skip_download:
            _LOGGER.info(
                "skip-download: pointing %s at pre-staged %s",
                adapter.name,
                staging_dir,
            )
            _restore_pre_staged(adapter, staging_dir)
        else:
            _LOGGER.info("Staging %s -> %s", adapter.name, staging_dir)
            staging_dir.mkdir(parents=True, exist_ok=True)
            adapter.stage(staging_dir)

        adapters.append(adapter)

    # ---- Invoke the merge pipeline (task 3.9) ----------------------------
    pipeline_result = _invoke_pipeline(
        adapters,
        alias_table_path=alias_table_path,
        local_manifest_path=local_manifest_path,
        out_root=out_root,
        unmapped_policy=unmapped_policy,
        skip_download=skip_download,
        min_samples_per_class=min_samples_per_class,
        map_unmapped_to_normalized=map_unmapped_to_normalized,
    )

    # ---- Per-adapter sample counts (independent of pipeline result) ------
    # We compute these by re-walking the staging dirs via iter_samples()
    # so the summary stays accurate even when ``run_ingestion_pipeline``
    # returns an opaque object.
    per_adapter_counts: dict[str, int] = {}
    for adapter in adapters:
        try:
            per_adapter_counts[adapter.name] = sum(1 for _ in adapter.iter_samples())
        except Exception as exc:  # noqa: BLE001 - never let this kill the run
            _LOGGER.warning(
                "Could not enumerate samples for %s: %s", adapter.name, exc
            )
            per_adapter_counts[adapter.name] = -1

    summary: dict[str, Any] = {
        "skip_download": skip_download,
        "out_root": str(out_root),
        "staging_dirs": {name: str(p) for name, p in staging_dirs.items()},
        "per_adapter_counts": per_adapter_counts,
        "external_manifest": pipeline_result.get("external_manifest"),
        "final_manifest": pipeline_result.get("final_manifest"),
        "trainable_manifest": pipeline_result.get("trainable_manifest"),
        "excluded_classes_report": pipeline_result.get("excluded_classes_report"),
        "trainable_class_count": pipeline_result.get("trainable_class_count"),
        "trainable_sample_count": pipeline_result.get("trainable_sample_count"),
        "excluded_class_count": pipeline_result.get("excluded_class_count"),
        "min_samples_per_class": pipeline_result.get("min_samples_per_class"),
        "map_unmapped_to_normalized": pipeline_result.get("map_unmapped_to_normalized"),
        "pipeline_status": pipeline_result.get("status", "ok"),
        "pipeline_message": pipeline_result.get("message"),
    }
    return summary


def _invoke_pipeline(
    adapters: list[ExternalAdapter],
    *,
    alias_table_path: Path,
    local_manifest_path: Path,
    out_root: Path,
    unmapped_policy: str,
    skip_download: bool,
    min_samples_per_class: int | None,
    map_unmapped_to_normalized: bool,
) -> dict[str, Any]:
    """Call ``vsl.ingestion.pipeline.run_ingestion_pipeline`` if available.

    Task 3.9 (the actual ``pipeline.py`` module) is implemented in
    parallel; this script imports it lazily and returns a clear
    diagnostic when the module is missing or its API has not yet
    stabilised. The returned dict carries enough state for the summary
    block regardless of which branch was taken.
    """
    try:
        # Imported lazily so that importing this script is safe even
        # before task 3.9 lands (per the task description).
        from vsl.ingestion import pipeline as _pipeline  # type: ignore[attr-defined]
    except ImportError as exc:
        _LOGGER.error(
            "vsl.ingestion.pipeline is not importable; task 3.9 may not yet "
            "be implemented. Skipping merge step. ImportError: %s",
            exc,
        )
        return {
            "status": "pipeline_missing",
            "message": (
                "vsl.ingestion.pipeline.run_ingestion_pipeline is unavailable; "
                "adapters were staged but no merged manifest was written."
            ),
            "external_manifest": None,
            "final_manifest": None,
        }

    runner = getattr(_pipeline, "run_ingestion_pipeline", None)
    if runner is None:
        _LOGGER.error(
            "vsl.ingestion.pipeline imported but is missing "
            "'run_ingestion_pipeline'; cannot merge."
        )
        return {
            "status": "pipeline_missing",
            "message": (
                "vsl.ingestion.pipeline imported but does not expose "
                "run_ingestion_pipeline; adapters were staged only."
            ),
            "external_manifest": None,
            "final_manifest": None,
        }

    # The exact signature of run_ingestion_pipeline is owned by task 3.9.
    # We pass the adapter list and every flag we have, and tolerate either
    # a dict-shaped result or a plain object whose attributes match.
    try:
        result: Any = runner(
            adapters,
            alias_table_path=alias_table_path,
            local_manifest_path=local_manifest_path,
            out_root=out_root,
            unmapped_policy=unmapped_policy,
            skip_download=skip_download,
            min_samples_per_class=min_samples_per_class,
            map_unmapped_to_normalized=map_unmapped_to_normalized,
        )
    except TypeError as exc:
        # Signature mismatch with task 3.9's eventual API. Surface it
        # rather than crashing so the operator can adjust the kwargs.
        _LOGGER.error(
            "run_ingestion_pipeline rejected our kwargs (task 3.9 signature "
            "may differ): %s",
            exc,
        )
        return {
            "status": "pipeline_signature_mismatch",
            "message": (
                f"run_ingestion_pipeline raised TypeError: {exc!s}. "
                "Update scripts/run_ingest.py once task 3.9 stabilises."
            ),
            "external_manifest": None,
            "final_manifest": None,
        }

    return _coerce_pipeline_result(result, out_root)


def _coerce_pipeline_result(result: Any, out_root: Path) -> dict[str, Any]:
    """Return a dict view of ``result`` with stable keys for the summary."""
    if isinstance(result, dict):
        external_manifest = result.get("external_manifest") or result.get(
            "external_manifest_path"
        )
        final_manifest = result.get("final_manifest") or result.get(
            "final_manifest_path"
        )
        trainable_manifest = result.get("trainable_manifest") or result.get(
            "trainable_manifest_path"
        )
        excluded_classes_report = result.get("excluded_classes_report") or result.get(
            "excluded_classes_report_path"
        )
        status = result.get("status", "ok")
        message = result.get("message")
        trainable_class_count = result.get("trainable_class_count")
        trainable_sample_count = result.get("trainable_sample_count")
        excluded_class_count = result.get("excluded_class_count")
        min_samples_per_class = result.get("min_samples_per_class")
        map_unmapped_to_normalized = result.get("map_unmapped_to_normalized")
    else:
        external_manifest = getattr(result, "external_manifest", None)
        final_manifest = getattr(result, "final_manifest", None)
        trainable_manifest = getattr(result, "trainable_manifest", None)
        excluded_classes_report = getattr(result, "excluded_classes_report", None)
        status = getattr(result, "status", "ok")
        message = getattr(result, "message", None)
        trainable_class_count = getattr(result, "trainable_class_count", None)
        trainable_sample_count = getattr(result, "trainable_sample_count", None)
        excluded_class_count = getattr(result, "excluded_class_count", None)
        min_samples_per_class = getattr(result, "min_samples_per_class", None)
        map_unmapped_to_normalized = getattr(result, "map_unmapped_to_normalized", None)

    # Fall back to the conventional output paths from design Component 2 if
    # the pipeline did not expose them on its result.
    if external_manifest is None:
        candidate = out_root / "manifests" / "external_merged.parquet"
        if candidate.is_file():
            external_manifest = str(candidate)
    if final_manifest is None:
        candidate = out_root / "manifests" / "final_merged.parquet"
        if candidate.is_file():
            final_manifest = str(candidate)

    return {
        "status": status,
        "message": message,
        "external_manifest": str(external_manifest) if external_manifest else None,
        "final_manifest": str(final_manifest) if final_manifest else None,
        "trainable_manifest": str(trainable_manifest) if trainable_manifest else None,
        "excluded_classes_report": (
            str(excluded_classes_report) if excluded_classes_report else None
        ),
        "trainable_class_count": trainable_class_count,
        "trainable_sample_count": trainable_sample_count,
        "excluded_class_count": excluded_class_count,
        "min_samples_per_class": min_samples_per_class,
        "map_unmapped_to_normalized": map_unmapped_to_normalized,
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _print_summary(summary: dict[str, Any]) -> None:
    """Print a fixed-format summary block for human + grep consumption."""
    lines = [
        "=" * 60,
        "Ingestion pipeline summary",
        "-" * 60,
        f"  skip_download   : {summary['skip_download']}",
        f"  out_root        : {summary['out_root']}",
        f"  pipeline_status : {summary['pipeline_status']}",
    ]
    if summary.get("pipeline_message"):
        lines.append(f"  pipeline_msg    : {summary['pipeline_message']}")

    lines.append("  staging_dirs    :")
    for name, path in summary["staging_dirs"].items():
        lines.append(f"    - {name}: {path}")

    lines.append("  per_adapter_counts:")
    for name, count in summary["per_adapter_counts"].items():
        lines.append(f"    - {name}: {count}")

    if summary.get("external_manifest"):
        lines.append(f"  external_manifest: {summary['external_manifest']}")
    if summary.get("final_manifest"):
        lines.append(f"  final_manifest   : {summary['final_manifest']}")
    if summary.get("trainable_manifest"):
        lines.append(f"  trainable_manifest: {summary['trainable_manifest']}")
        lines.append(f"  min_samples/class: {summary['min_samples_per_class']}")
        lines.append(f"  map_unmapped_norm: {summary['map_unmapped_to_normalized']}")
        lines.append(f"  trainable_classes: {summary['trainable_class_count']}")
        lines.append(f"  trainable_samples: {summary['trainable_sample_count']}")
        lines.append(f"  excluded_classes : {summary['excluded_class_count']}")
    if summary.get("excluded_classes_report"):
        lines.append(f"  excluded_report  : {summary['excluded_classes_report']}")

    lines.append("=" * 60)
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    try:
        cfg = load_run(config_path, dotlist=list(args.overrides))
    except Exception as exc:
        sys.stderr.write(
            f"ERROR: failed to load config {config_path}\n"
            f"  {type(exc).__name__}: {exc}\n"
        )
        return 2

    run_id = str(cfg["run_id"])
    seed = int(cfg["seed"])

    run_dir = assert_under_root(PROJECT_ROOT / "runs" / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Set up logging *before* any pipeline work so the resolved-config dump
    # and any seeding diagnostics land in run.log.
    log_level = str(OmegaConf.select(cfg, "logging.level", default="INFO"))
    setup_logging(run_dir, level=log_level)

    # Dump the resolved config so the run is reproducible on re-launch.
    resolved_path = dump_resolved(cfg, run_dir)
    _LOGGER.info("Wrote resolved config to %s", resolved_path)

    # Seed every PRNG before touching adapters; some adapters delegate to
    # libraries (huggingface_hub, datasets) that consult global RNGs.
    seed_all(seed)

    try:
        summary = _run_ingestion(
            cfg,
            skip_download=bool(args.skip_download),
            out_root_override=args.out_root,
        )
    except Exception as exc:
        _LOGGER.exception("Ingestion pipeline failed: %s", exc)
        sys.stderr.write(
            f"ERROR: ingestion pipeline failed: {type(exc).__name__}: {exc}\n"
        )
        sys.stderr.write(traceback.format_exc())
        return 1

    _print_summary(summary)
    _LOGGER.info("Ingestion pipeline summary", extra=summary)

    # When the pipeline module is missing (task 3.9 not yet landed), exit
    # with a documented non-zero code so CI users notice while keeping the
    # adapter staging phase green.
    if summary.get("pipeline_status") in {
        "pipeline_missing",
        "pipeline_signature_mismatch",
    }:
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
