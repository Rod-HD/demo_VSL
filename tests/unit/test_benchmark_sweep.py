from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_benchmark_sweep.py"
_SPEC = importlib.util.spec_from_file_location("run_benchmark_sweep", _SCRIPT_PATH)
assert _SPEC is not None
run_benchmark_sweep = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = run_benchmark_sweep
_SPEC.loader.exec_module(run_benchmark_sweep)


def test_build_full_sweep_grid_has_36_runs() -> None:
    runs = run_benchmark_sweep.build_sweep_runs()

    assert len(runs) == 36
    assert runs[0].run_id == "sweep_mediapipe_bilstm_balanced_seed1"
    assert runs[-1].run_id == "sweep_mmpose_stgcn_minimal_seed3"


def test_baseline_subset_matches_task_8_7_shape() -> None:
    runs = run_benchmark_sweep.build_sweep_runs(subset="baseline")

    assert len(runs) == 6
    assert {run.backend for run in runs} == {"mediapipe", "mmpose"}
    assert {run.architecture for run in runs} == {"bilstm"}
    assert {run.schema for run in runs} == {"balanced"}
    assert {run.seed for run in runs} == {1, 2, 3}


def test_sweep_run_overrides_include_backend_schema_and_seed() -> None:
    run = run_benchmark_sweep.SweepRun(
        backend="mmpose",
        architecture="stgcn",
        schema="minimal",
        seed=3,
    )

    overrides = run.overrides(batch_size=8)

    assert f"run_id={run.run_id}" in overrides
    assert "data.backend=mmpose" in overrides
    assert "model.architecture=stgcn" in overrides
    assert "model.k=63" in overrides
    assert "model.d=2" in overrides
    assert "model.schema_name=mmpose_wholebody_minimal" in overrides
    assert "benchmark.schema=minimal" in overrides
    assert "benchmark.schema_name=mmpose_wholebody_minimal" in overrides
    assert "data.manifest_path=data/manifests/final_trainable_extracted_minimal.parquet" in overrides
    assert "training.batch_size=8" in overrides


def test_smoke_subset_can_be_limited() -> None:
    runs = run_benchmark_sweep.build_sweep_runs(subset="smoke", max_runs=1)

    assert [run.run_id for run in runs] == ["sweep_mediapipe_bilstm_balanced_seed1"]
