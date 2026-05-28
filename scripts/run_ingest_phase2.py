"""Failure-tolerant driver for the Phase 2 real ingestion (task 3.11).

Wraps the standard ``vsl.ingestion.pipeline.run_ingestion_pipeline`` with
two pieces of operational hardening that the optional task 3.11 requires
but the production CLI ``scripts/run_ingest.py`` does not:

1. **Per-adapter fault isolation**. Each adapter is staged in its own
   ``try/except`` block with up to ``MAX_STAGE_ATTEMPTS`` retries. If an
   adapter exhausts its retries we record the failure under
   ``data/reports/ingestion_{name}.json`` with ``status="failed"`` and
   continue with the remaining adapters. The merged manifest then carries
   only rows from the adapters that succeeded plus the local 546-class
   manifest.

2. **D-drive cache enforcement**. The HuggingFace and ``datasets``
   library caches are explicitly pinned to
   ``D:/Duy/LVCF/DACD/model/external/_hf_cache/`` *before* any HF import
   so neither library can fall back to ``~/.cache/huggingface`` (which on
   this machine sits on the C drive and would violate Requirement 11.1).
   The env vars are set in :func:`os.environ` rather than ``setx`` so the
   change is process-local.

This script is intended for the optional Phase 2 task 3.11 only. All
unit + integration testing of the underlying pipeline lives in
``tests/unit/test_ingestion_pipeline.py``.

Validates: Requirements 2.1, 2.5, 11.1, 11.6.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Pin HF / datasets caches to the D drive BEFORE any HF import.
# ---------------------------------------------------------------------------
import os as _os  # noqa: E402  (kept first; intentional)
from pathlib import Path as _Path  # noqa: E402

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
_HF_CACHE = _PROJECT_ROOT / "external" / "_hf_cache"
_HF_HUB = _HF_CACHE / "hub"
_HF_DATASETS = _HF_CACHE / "datasets"
for _p in (_HF_CACHE, _HF_HUB, _HF_DATASETS):
    _p.mkdir(parents=True, exist_ok=True)

# These four variables together cover both the legacy and current cache
# resolution paths used by huggingface_hub, datasets, and transformers.
_os.environ["HF_HOME"] = str(_HF_CACHE)
_os.environ["HF_HUB_CACHE"] = str(_HF_HUB)
_os.environ["HF_DATASETS_CACHE"] = str(_HF_DATASETS)
_os.environ["HUGGINGFACE_HUB_CACHE"] = str(_HF_HUB)
# Belt-and-braces: also pin the legacy XDG cache home so any incidental
# library that consults ``~/.cache`` lands on D as well.
_os.environ["XDG_CACHE_HOME"] = str(_HF_CACHE.parent)

# ---------------------------------------------------------------------------
# Standard imports (after the env-var pin).
# ---------------------------------------------------------------------------
import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Sequence  # noqa: E402

_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from omegaconf import OmegaConf  # noqa: E402

from vsl.common.config import dump_resolved, load_run  # noqa: E402
from vsl.common.logging import setup as setup_logging  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.common.seeding import seed_all  # noqa: E402
from vsl.ingestion.adapters.base import ExternalAdapter  # noqa: E402
from vsl.ingestion.adapters.multi_vsl import MultiVslAdapter  # noqa: E402
from vsl.ingestion.adapters.qipedc import QipedcAdapter  # noqa: E402
from vsl.ingestion.adapters.voya_vsl import VoyaVslAdapter  # noqa: E402
from vsl.ingestion.adapters.vsl400 import Vsl400Adapter  # noqa: E402
from vsl.ingestion.pipeline import REPORT_FILENAME_TEMPLATE, run_ingestion_pipeline  # noqa: E402

_LOGGER = logging.getLogger("vsl.scripts.run_ingest_phase2")

#: Up-to-N attempts per adapter. ``stage()`` is idempotent (it picks up
#: where it left off via ``staged.json``) so a retry simply resumes.
MAX_STAGE_ATTEMPTS: int = 2

#: Adapter name → class. Mirrors ``scripts/run_ingest.py`` but kept local
#: so this script can be used independently.
_ADAPTER_REGISTRY: dict[str, type[ExternalAdapter]] = {
    MultiVslAdapter.name: MultiVslAdapter,
    Vsl400Adapter.name: Vsl400Adapter,
    VoyaVslAdapter.name: VoyaVslAdapter,
    QipedcAdapter.name: QipedcAdapter,
}

_ADAPTER_KWARG_WHITELIST: dict[str, frozenset[str]] = {
    MultiVslAdapter.name: frozenset({"hf_repo_id", "git_url"}),
    Vsl400Adapter.name: frozenset({"record_id", "zenodo_api_base"}),
    VoyaVslAdapter.name: frozenset(
        {"repo_id", "split", "keypoint_schema", "target_labels_path"}
    ),
    QipedcAdapter.name: frozenset({"kaggle_executable"}),
}


def _resolve_under_project_root(p: str | _Path) -> _Path:
    path = _Path(p)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _build_adapter(spec: dict[str, Any]) -> tuple[ExternalAdapter, _Path]:
    name = spec.get("name")
    if not isinstance(name, str) or name not in _ADAPTER_REGISTRY:
        raise ValueError(
            f"adapter name must be one of {sorted(_ADAPTER_REGISTRY)!r}, got {name!r}"
        )
    staging_dir_raw = spec.get("staging_dir")
    if not isinstance(staging_dir_raw, str) or not staging_dir_raw:
        raise ValueError(f"staging_dir is required for adapter {name!r}")
    staging_dir = _resolve_under_project_root(staging_dir_raw)
    allowed = _ADAPTER_KWARG_WHITELIST[name]
    kwargs: dict[str, Any] = {}
    for key, value in spec.items():
        if key in {"name", "staging_dir"}:
            continue
        if key not in allowed:
            raise ValueError(
                f"adapter {name!r}: unsupported field {key!r}; allowed: {sorted(allowed)!r}"
            )
        kwargs[key] = value
    cls = _ADAPTER_REGISTRY[name]
    return cls(**kwargs), staging_dir


def _stage_with_retries(
    adapter: ExternalAdapter,
    staging_dir: _Path,
) -> tuple[bool, str | None, float]:
    """Stage ``adapter`` with up to :data:`MAX_STAGE_ATTEMPTS` retries.

    Returns ``(succeeded, error_message, wall_clock_seconds)``. The wall
    clock covers all retry attempts so the operator can tell which adapter
    chewed through the network budget.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    last_error: str | None = None
    started = time.monotonic()
    for attempt in range(1, MAX_STAGE_ATTEMPTS + 1):
        try:
            _LOGGER.info(
                "stage[%s] attempt %d/%d -> %s",
                adapter.name,
                attempt,
                MAX_STAGE_ATTEMPTS,
                staging_dir,
            )
            adapter.stage(staging_dir)
            elapsed = time.monotonic() - started
            _LOGGER.info(
                "stage[%s] succeeded on attempt %d (%.1fs)",
                adapter.name,
                attempt,
                elapsed,
            )
            return True, None, elapsed
        except Exception as exc:  # noqa: BLE001 - we catch everything by design
            last_error = f"{type(exc).__name__}: {exc}"
            _LOGGER.warning(
                "stage[%s] attempt %d/%d failed: %s",
                adapter.name,
                attempt,
                MAX_STAGE_ATTEMPTS,
                last_error,
            )
            _LOGGER.debug("stage[%s] traceback:\n%s", adapter.name, traceback.format_exc())
    elapsed = time.monotonic() - started
    return False, last_error, elapsed


def _write_failure_report(
    *,
    adapter: ExternalAdapter,
    staging_dir: _Path,
    error_message: str,
    out_root: _Path,
    elapsed: float,
) -> _Path:
    """Persist a ``status="failed"`` per-adapter report.

    Uses the same filename convention as the success path so a downstream
    consumer can rely on ``data/reports/ingestion_{source}.json`` always
    existing after a run, regardless of outcome.
    """
    reports_root = out_root / "reports"
    reports_root.mkdir(parents=True, exist_ok=True)
    report = {
        "name": adapter.name,
        "source_url": getattr(adapter, "source_url", None),
        "access_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "failed",
        "error": error_message,
        "staging_dir": str(staging_dir),
        "wall_clock_seconds": round(elapsed, 2),
        "attempts": MAX_STAGE_ATTEMPTS,
        "n_samples_collected": 0,
        "n_samples_mapped": 0,
        "n_samples_dropped": 0,
        "mapping_policy": None,
        "dropped_label_counts": {},
    }
    path = reports_root / REPORT_FILENAME_TEMPLATE.format(source=adapter.name)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ingest_phase2.py",
        description=(
            "Failure-tolerant Phase 2 real-ingestion driver (task 3.11). Stages "
            "each configured external adapter independently with up to "
            f"{MAX_STAGE_ATTEMPTS} retries, records per-adapter outcomes under "
            "data/reports/ingestion_{name}.json, and merges only the successful "
            "adapters into the final manifest."
        ),
    )
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of adapter names to run (default: all configured).",
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        default=None,
        help="Optional adapter names to skip entirely.",
    )
    parser.add_argument("overrides", nargs="*")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    config_path = _Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    cfg = load_run(config_path, dotlist=list(args.overrides))

    run_id = str(cfg["run_id"])
    seed = int(cfg["seed"])

    run_dir = assert_under_root(PROJECT_ROOT / "runs" / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    log_level = str(OmegaConf.select(cfg, "logging.level", default="INFO"))
    setup_logging(run_dir, level=log_level)

    resolved_path = dump_resolved(cfg, run_dir)
    _LOGGER.info("Wrote resolved config to %s", resolved_path)
    _LOGGER.info("HF_HOME=%s", _os.environ.get("HF_HOME"))
    _LOGGER.info("HF_HUB_CACHE=%s", _os.environ.get("HF_HUB_CACHE"))
    _LOGGER.info("HF_DATASETS_CACHE=%s", _os.environ.get("HF_DATASETS_CACHE"))

    seed_all(seed)

    ingestion_cfg = OmegaConf.select(cfg, "ingestion")
    if ingestion_cfg is None:
        _LOGGER.error("Run config %s is missing 'ingestion' section", config_path)
        return 2

    raw_adapters = OmegaConf.to_container(
        OmegaConf.select(ingestion_cfg, "adapters", default=[]), resolve=True
    )
    if not raw_adapters:
        _LOGGER.error("ingestion.adapters is empty; nothing to do")
        return 2

    only = set(args.only) if args.only else None
    skip = set(args.skip) if args.skip else set()

    adapter_specs: list[dict[str, Any]] = []
    for spec in raw_adapters:
        if not isinstance(spec, dict):
            raise ValueError(f"adapter spec must be a mapping, got {type(spec).__name__}")
        name = spec.get("name")
        if only is not None and name not in only:
            continue
        if name in skip:
            continue
        adapter_specs.append(spec)

    out_root = _resolve_under_project_root(
        OmegaConf.select(ingestion_cfg, "out_root", default="data")
    )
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

    successes: list[ExternalAdapter] = []
    successes_staging_root = _Path()
    per_adapter_status: dict[str, dict[str, Any]] = {}

    # Stage each adapter independently; failures are recorded but not fatal.
    overall_started = time.monotonic()
    for spec in adapter_specs:
        adapter, staging_dir = _build_adapter(spec)
        success, error, elapsed = _stage_with_retries(adapter, staging_dir)
        per_adapter_status[adapter.name] = {
            "succeeded": success,
            "error": error,
            "wall_clock_seconds": round(elapsed, 2),
            "staging_dir": str(staging_dir),
        }
        if success:
            successes.append(adapter)
        else:
            _LOGGER.error(
                "stage[%s] giving up after %d attempts; recording failure report",
                adapter.name,
                MAX_STAGE_ATTEMPTS,
            )
            _write_failure_report(
                adapter=adapter,
                staging_dir=staging_dir,
                error_message=error or "unknown error",
                out_root=out_root,
                elapsed=elapsed,
            )

    # Run the merge pipeline against the successful adapters only. The
    # pipeline itself re-stages each adapter (it's a no-op now thanks to
    # ``staged.json``) and emits the final manifest + per-source success
    # reports.
    pipeline_summary: dict[str, Any] | None = None
    pipeline_error: str | None = None
    if successes:
        # The pipeline writes per-adapter staging under its own root; we
        # reuse the configured staging dirs directly so the merge reads
        # the existing on-disk staging.
        try:
            pipeline_summary = run_ingestion_pipeline(
                successes,
                staging_root=PROJECT_ROOT / "external",
                alias_table_path=alias_table_path,
                local_manifest_path=local_manifest_path,
                out_root=out_root,
                unmapped_policy=unmapped_policy,
            )
        except Exception as exc:  # noqa: BLE001
            pipeline_error = f"{type(exc).__name__}: {exc}"
            _LOGGER.exception("merge pipeline raised: %s", pipeline_error)
    else:
        _LOGGER.warning("no adapters succeeded; skipping merge pipeline")

    overall_elapsed = time.monotonic() - overall_started

    summary = {
        "run_id": run_id,
        "config_path": str(config_path),
        "out_root": str(out_root),
        "hf_cache": str(_HF_CACHE),
        "wall_clock_seconds": round(overall_elapsed, 2),
        "adapters": per_adapter_status,
        "pipeline": pipeline_summary,
        "pipeline_error": pipeline_error,
    }

    summary_path = run_dir / "phase2_real_ingest_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    _LOGGER.info("Wrote summary to %s", summary_path)

    print("=" * 60)
    print("Phase 2 real-ingest summary")
    print("-" * 60)
    print(f"  run_dir          : {run_dir}")
    print(f"  out_root         : {out_root}")
    print(f"  hf_cache         : {_HF_CACHE}")
    print(f"  wall_clock_total : {overall_elapsed:.1f}s")
    print("  adapters:")
    for name, status in per_adapter_status.items():
        marker = "OK" if status["succeeded"] else "FAIL"
        print(f"    - [{marker}] {name} ({status['wall_clock_seconds']}s)")
        if status.get("error"):
            print(f"        error: {status['error']}")
    if pipeline_summary is not None:
        print(f"  external_manifest: {pipeline_summary.get('external_manifest_path')}")
        print(f"  final_manifest   : {pipeline_summary.get('final_manifest_path')}")
        print(f"  manifest_hash    : {pipeline_summary.get('manifest_hash')}")
        print(f"  dedup_dropped    : {pipeline_summary.get('dedup_dropped_count')}")
        per_source = pipeline_summary.get("per_source_counts", {})
        for src, counts in per_source.items():
            print(f"    {src}: collected={counts['collected']} mapped={counts['mapped']} dropped={counts['dropped']}")
    if pipeline_error is not None:
        print(f"  pipeline_error   : {pipeline_error}")
    print("=" * 60)

    # Non-zero exit if all adapters failed; otherwise zero (partial-success
    # is still a successful run for task 3.11 semantics).
    if not successes:
        return 1
    if pipeline_error is not None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
