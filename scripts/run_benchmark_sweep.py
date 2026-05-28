"""Run or preview the architecture/backend/schema benchmark sweep.

Validates: Requirements 6.1, 6.4, 7.4, 7.5.
Design: Component 7 - Trainer, Component 8 - Benchmark table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402


BACKENDS = ("mediapipe", "mmpose")
ARCHITECTURES = ("bilstm", "transformer", "stgcn")
SCHEMAS = ("balanced", "minimal")
SEEDS = (1, 2, 3)

BACKEND_DIMS = {
    "mediapipe": 3,
    "mmpose": 2,
}

SCHEMA_K = {
    "balanced": 80,
    "minimal": 63,
}

SCHEMA_NAMES = {
    ("mediapipe", "balanced"): "mediapipe_holistic_balanced",
    ("mediapipe", "minimal"): "mediapipe_holistic_minimal",
    ("mmpose", "balanced"): "mmpose_wholebody_balanced",
    ("mmpose", "minimal"): "mmpose_wholebody_minimal",
}

SCHEMA_MANIFESTS = {
    "balanced": "data/manifests/final_trainable_extracted.parquet",
    "minimal": "data/manifests/final_trainable_extracted_minimal.parquet",
}


@dataclass(frozen=True, slots=True)
class SweepRun:
    backend: str
    architecture: str
    schema: str
    seed: int

    @property
    def run_id(self) -> str:
        return f"sweep_{self.backend}_{self.architecture}_{self.schema}_seed{self.seed}"

    @property
    def k(self) -> int:
        return SCHEMA_K[self.schema]

    @property
    def d(self) -> int:
        return BACKEND_DIMS[self.backend]

    @property
    def schema_name(self) -> str:
        return SCHEMA_NAMES[(self.backend, self.schema)]

    def overrides(self, *, batch_size: int | None = None) -> list[str]:
        values = [
            f"run_id={self.run_id}",
            f"seed={self.seed}",
            f"data.backend={self.backend}",
            f"model.architecture={self.architecture}",
            f"model.k={self.k}",
            f"model.d={self.d}",
            f"model.schema_name={self.schema_name}",
            f"benchmark.extractor={self.backend}",
            f"benchmark.architecture={self.architecture}",
            f"benchmark.schema={self.schema}",
            f"benchmark.schema_name={self.schema_name}",
            f"data.manifest_path={SCHEMA_MANIFESTS[self.schema]}",
        ]
        if batch_size is not None:
            values.append(f"training.batch_size={int(batch_size)}")
        return values

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "backend": self.backend,
            "architecture": self.architecture,
            "schema": self.schema,
            "seed": int(self.seed),
            "k": int(self.k),
            "d": int(self.d),
            "schema_name": self.schema_name,
        }


def build_sweep_runs(
    *,
    backends: Sequence[str] = BACKENDS,
    architectures: Sequence[str] = ARCHITECTURES,
    schemas: Sequence[str] = SCHEMAS,
    seeds: Sequence[int] = SEEDS,
    subset: str = "all",
    max_runs: int | None = None,
) -> list[SweepRun]:
    """Create the ordered sweep grid, optionally narrowed to a subset."""
    _validate_choices("backend", backends, BACKENDS)
    _validate_choices("architecture", architectures, ARCHITECTURES)
    _validate_choices("schema", schemas, SCHEMAS)
    if subset not in {"all", "baseline", "smoke"}:
        raise ValueError("subset must be one of: all, baseline, smoke")

    if subset == "baseline":
        architectures = ("bilstm",)
        schemas = ("balanced",)
    elif subset == "smoke":
        backends = ("mediapipe",)
        architectures = ("bilstm",)
        schemas = ("balanced",)
        seeds = (1,)

    runs = [
        SweepRun(backend=backend, architecture=architecture, schema=schema, seed=int(seed))
        for backend in backends
        for architecture in architectures
        for schema in schemas
        for seed in seeds
    ]
    if max_runs is not None:
        if max_runs < 1:
            raise ValueError("max_runs must be >= 1")
        runs = runs[: int(max_runs)]
    return runs


def run_sweep(
    runs: Iterable[SweepRun],
    *,
    config_path: Path,
    dry_run: bool = False,
    resume: bool = True,
    batch_size: int | None = None,
) -> list[dict[str, object]]:
    """Run the planned sweep sequentially through ``scripts/run_train.py``."""
    config_path = _resolve_path(config_path)
    results: list[dict[str, object]] = []
    for run in runs:
        run_dir = assert_under_root(PROJECT_ROOT / "runs" / run.run_id)
        metrics_path = run_dir / "metrics.json"
        skipped = bool(resume and metrics_path.is_file())
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_train.py"),
            "--config",
            str(config_path),
            *run.overrides(batch_size=batch_size),
        ]
        record = run.to_dict()
        record["command"] = command
        record["skipped"] = skipped
        if dry_run or skipped:
            results.append(record)
            continue
        completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        record["returncode"] = int(completed.returncode)
        results.append(record)
        if completed.returncode != 0:
            raise RuntimeError(f"benchmark run failed: {run.run_id} exit={completed.returncode}")
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_benchmark_sweep.py",
        description="Run or preview the configured benchmark sweep.",
    )
    parser.add_argument("--config", default="configs/runs/train_default.yaml", help="Base train config.")
    parser.add_argument("--backend", action="append", choices=BACKENDS, default=None)
    parser.add_argument("--architecture", action="append", choices=ARCHITECTURES, default=None)
    parser.add_argument("--schema", action="append", choices=SCHEMAS, default=None)
    parser.add_argument("--seed", action="append", type=int, default=None)
    parser.add_argument("--subset", choices=("all", "baseline", "smoke"), default="all")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs without executing.")
    parser.add_argument("--no-resume", action="store_true", help="Run even when metrics.json exists.")
    parser.add_argument("--plan-json", default=None, help="Optional path to write the planned run list.")
    return parser


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _validate_choices(name: str, values: Sequence[str], allowed: Sequence[str]) -> None:
    invalid = sorted(set(values).difference(allowed))
    if invalid:
        raise ValueError(f"invalid {name} values: {invalid}")


def _print_summary(results: Sequence[dict[str, object]], *, dry_run: bool) -> None:
    print("=" * 60)
    print("Benchmark sweep summary")
    print("-" * 60)
    print(f"mode: {'dry-run' if dry_run else 'execute'}")
    print(f"runs: {len(results)}")
    print(f"skipped: {sum(1 for item in results if item.get('skipped'))}")
    for item in results:
        status = "skip" if item.get("skipped") else "plan" if dry_run else item.get("returncode", "run")
        print(
            f"  {status}: {item['run_id']} "
            f"({item['backend']}, {item['architecture']}, {item['schema']}, seed={item['seed']})"
        )
    print("=" * 60)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        runs = build_sweep_runs(
            backends=tuple(args.backend) if args.backend else BACKENDS,
            architectures=tuple(args.architecture) if args.architecture else ARCHITECTURES,
            schemas=tuple(args.schema) if args.schema else SCHEMAS,
            seeds=tuple(args.seed) if args.seed else SEEDS,
            subset=str(args.subset),
            max_runs=args.max_runs,
        )
        results = run_sweep(
            runs,
            config_path=_resolve_path(args.config),
            dry_run=bool(args.dry_run),
            resume=not bool(args.no_resume),
            batch_size=args.batch_size,
        )
        if args.plan_json:
            plan_path = _resolve_path(args.plan_json)
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
        _print_summary(results, dry_run=bool(args.dry_run))
        return 0
    except Exception as exc:
        sys.stderr.write(f"ERROR: benchmark sweep failed: {type(exc).__name__}: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
