"""CLI driver for the Phase 1 curation pipeline (task 2.10).

Usage
-----
    python scripts/run_curation.py --config configs/runs/curation_default.yaml
    python scripts/run_curation.py --config configs/runs/curation_default.yaml \\
        curation.expected_vocab_size=546

The CLI:

1. Parses ``--config <path>`` and any number of OmegaConf-style dotlist
   overrides (e.g. ``curation.expected_vocab_size=546``) following the
   convention from design.md "Cross-cutting Concerns - Configuration System".
2. Loads the run config via :func:`vsl.common.config.load_run`.
3. Builds the per-run directory ``runs/{run_id}/`` and dumps the resolved
   config there via :func:`vsl.common.config.dump_resolved`.
4. Seeds every supported PRNG via :func:`vsl.common.seeding.seed_all`.
5. Sets up rich-console + JSON-line file logging via
   :func:`vsl.common.logging.setup`.
6. Parses ``Dataset/label.xlsx`` via :func:`parse_label_xlsx`.
7. Runs the curation pipeline:

   * :func:`build_nam_vocabulary` + :func:`assert_vocab_size` (default 546).
   * :func:`filter_nam_and_chung_overlap` to retain the 546-class target.
   * :func:`assign_label_class_idx` for the deterministic class index.
   * :func:`deduplicate` (writes the dedup log per Requirement 1.4).
   * :func:`resolve_video_paths` + :func:`emit_missing_files_report` for
     Requirement 1.3.
   * :func:`emit_curated_manifest` for Requirement 1.5.

8. Prints a one-line summary (total, retained, missing, dedup_count,
   vocab_size, manifest_hash).
9. Exits non-zero on any failure (vocabulary size mismatch, path-escape,
   missing label.xlsx, ...).

Validates: Requirements 1.1, 1.5, 11.5.
Design: Component 1 Curation Pipeline, Cross-cutting Concerns -
Configuration System.
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path
from typing import Sequence

# Ensure ``import vsl.*`` works when this file is executed directly as a
# script (``python scripts/run_curation.py``) before the package is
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
from vsl.curation.label_xlsx_parser import parse_label_xlsx  # noqa: E402
from vsl.curation.pipeline import (  # noqa: E402
    EXPECTED_NAM_VOCAB_SIZE,
    assert_vocab_size,
    assign_label_class_idx,
    build_nam_vocabulary,
    deduplicate,
    emit_curated_manifest,
    emit_missing_files_report,
    filter_nam_and_chung_overlap,
    resolve_video_paths,
)


_LOGGER = logging.getLogger("vsl.scripts.run_curation")


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for this CLI.

    The parser intentionally accepts a free-form list of positional
    ``key=value`` strings after ``--config`` so callers can pass OmegaConf
    dotlist overrides exactly the way design.md "Cross-cutting Concerns -
    Configuration System" describes them (e.g.
    ``curation.expected_vocab_size=546``). Hydra-style ``+key=value`` /
    ``++key=value`` prefixes are also accepted; they are stripped by
    :mod:`vsl.common.config` before forwarding to ``OmegaConf.from_dotlist``.
    """
    parser = argparse.ArgumentParser(
        prog="run_curation.py",
        description=(
            "Phase 1 curation pipeline: parse Dataset/label.xlsx, filter to the "
            "Nam-dialect 546-class vocabulary, deduplicate, resolve video paths, "
            "report missing files, and emit data/manifests/nam_546_local.parquet."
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
        "overrides",
        nargs="*",
        help=(
            "Optional OmegaConf dotlist overrides, e.g. "
            "'curation.expected_vocab_size=546' or "
            "'+curation.label_xlsx=Dataset/other.xlsx'."
        ),
    )
    return parser


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _resolve_under_project_root(p: str | Path) -> Path:
    """Resolve ``p`` to an absolute path under :data:`PROJECT_ROOT`.

    Paths that are already absolute are passed through to
    :func:`assert_under_root`. Relative paths are anchored at
    :data:`PROJECT_ROOT` so a config can ship friendly relative paths like
    ``Dataset/label.xlsx`` and the CLI still asserts the resulting absolute
    path stays under the D-drive root (Requirement 11.6).
    """
    path = Path(p)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _run_curation(cfg: DictConfig, run_dir: Path) -> dict[str, object]:
    """Execute the full curation pipeline and return a summary dict.

    The summary keys are kept stable so the integration test in
    ``tests/integration/test_run_curation_cli.py`` and any future
    notebook-style consumer can pin them.
    """
    curation_cfg = OmegaConf.select(cfg, "curation")
    if curation_cfg is None:
        raise ValueError(
            "Run config is missing the 'curation' section; see "
            "configs/runs/curation_default.yaml for a template."
        )

    # --- Resolve every input/output path under PROJECT_ROOT -----------------
    label_xlsx_path = _resolve_under_project_root(
        OmegaConf.select(curation_cfg, "label_xlsx", default="Dataset/label.xlsx")
    )
    video_root = _resolve_under_project_root(
        OmegaConf.select(
            curation_cfg, "video_root", default="Dataset/Video/Nam"
        )
    )
    manifest_output = _resolve_under_project_root(
        OmegaConf.select(
            curation_cfg,
            "manifest_output",
            default="data/manifests/nam_546_local.parquet",
        )
    )
    missing_report = _resolve_under_project_root(
        OmegaConf.select(
            curation_cfg,
            "missing_files_report",
            default="data/reports/missing_files_report.csv",
        )
    )
    dedup_log = _resolve_under_project_root(
        OmegaConf.select(
            curation_cfg, "dedup_log", default="data/reports/dedup_log.csv"
        )
    )
    expected_vocab_size = int(
        OmegaConf.select(
            curation_cfg, "expected_vocab_size", default=EXPECTED_NAM_VOCAB_SIZE
        )
    )
    manifest_version = str(
        OmegaConf.select(curation_cfg, "manifest_version", default="1.0")
    )

    _LOGGER.info("Curation paths resolved", extra={
        "label_xlsx": str(label_xlsx_path),
        "video_root": str(video_root),
        "manifest_output": str(manifest_output),
        "missing_files_report": str(missing_report),
        "dedup_log": str(dedup_log),
        "expected_vocab_size": expected_vocab_size,
        "run_dir": str(run_dir),
    })

    # --- Step 1: parse the source spreadsheet -------------------------------
    raw_df = parse_label_xlsx(label_xlsx_path)
    total_rows = len(raw_df)
    _LOGGER.info("Parsed %d row(s) from %s", total_rows, label_xlsx_path)

    # --- Step 2: build vocabulary + assert size -----------------------------
    vocab = build_nam_vocabulary(raw_df)
    assert_vocab_size(vocab, expected=expected_vocab_size)

    # --- Step 3: filter to Nam + Chung-overlap ------------------------------
    filtered_df = filter_nam_and_chung_overlap(raw_df, vocab)

    # --- Step 4: deterministic class index ---------------------------------
    indexed_df = assign_label_class_idx(filtered_df, vocab)

    # --- Step 5: deduplicate (writes the dedup log) ------------------------
    deduped_df, removed_log = deduplicate(indexed_df, log_path=dedup_log)
    dedup_count = int(len(removed_log))

    # --- Step 6: resolve video paths + missing files report ----------------
    resolved_df = resolve_video_paths(deduped_df, video_root)
    emit_missing_files_report(resolved_df, missing_report)
    missing_count = int((~resolved_df["exists_on_disk"].astype(bool)).sum())
    retained = int(len(resolved_df))

    # --- Step 7: emit the curated manifest ---------------------------------
    # The local corpus is now an audit source, not the global trainable
    # vocabulary gate. Missing local videos are recorded in the missing-files
    # report; trainable coverage is enforced later by dataset selection over
    # the merged all-source manifest.
    written_path, manifest_hash = emit_curated_manifest(
        resolved_df, manifest_output, manifest_version=manifest_version
    )

    summary: dict[str, object] = {
        "total": total_rows,
        "retained": retained,
        "missing": missing_count,
        "dedup_count": dedup_count,
        "vocab_size": len(vocab),
        "manifest_hash": manifest_hash,
        "manifest_path": str(written_path),
        "missing_files_report": str(missing_report),
        "dedup_log": str(dedup_log),
    }
    return summary


def _print_summary(summary: dict[str, object]) -> None:
    """Print a fixed-format one-block summary for human and grep consumption.

    The keys printed match the task specification:
    ``total, retained, missing, dedup_count, vocab_size, manifest_hash``.
    """
    lines = [
        "=" * 60,
        "Curation pipeline summary",
        "-" * 60,
        f"  total          : {summary['total']}",
        f"  retained       : {summary['retained']}",
        f"  missing        : {summary['missing']}",
        f"  dedup_count    : {summary['dedup_count']}",
        f"  vocab_size     : {summary['vocab_size']}",
        f"  manifest_hash  : {summary['manifest_hash']}",
        f"  manifest_path  : {summary['manifest_path']}",
        "=" * 60,
    ]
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
    except Exception as exc:  # config errors should be loud and non-zero.
        sys.stderr.write(
            f"ERROR: failed to load config {config_path}\n  {type(exc).__name__}: {exc}\n"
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

    # Seed every PRNG before touching the dataset; even though curation is
    # deterministic by construction, Requirement 11.5 requires every entry
    # point to seed.
    seed_all(seed)

    try:
        summary = _run_curation(cfg, run_dir)
    except Exception as exc:
        # Log the full traceback into ``run.log`` and surface a concise
        # diagnostic on stderr so CI can grep the last line.
        _LOGGER.exception("Curation pipeline failed: %s", exc)
        sys.stderr.write(
            f"ERROR: curation pipeline failed: {type(exc).__name__}: {exc}\n"
        )
        sys.stderr.write(traceback.format_exc())
        return 1

    _print_summary(summary)
    _LOGGER.info("Curation pipeline summary", extra=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
