from __future__ import annotations

import json

import torch

from vsl.common.paths import PROJECT_ROOT
from vsl.models import BiLSTMClassifier, BiLSTMConfig
from vsl.training import (
    Batch,
    Trainer,
    TrainerConfig,
    materialize_run_directory,
    replace_classifier_head,
    run_hpo,
    run_with_oom_retry,
    set_backbone_trainable,
)
from vsl.training import checkpoint as checkpoint_module


def test_materialize_run_directory_contract(monkeypatch) -> None:
    monkeypatch.setattr(checkpoint_module, "_git_sha", lambda: "abc123\n")
    monkeypatch.setattr(checkpoint_module, "_pip_freeze", lambda: "torch==test\n")

    run_dir = materialize_run_directory("pytest_train_contract", seed=7)

    assert (run_dir.root / "seed.txt").read_text(encoding="utf-8").strip() == "7"
    assert (run_dir.root / "git_sha.txt").read_text(encoding="utf-8").strip() == "abc123"
    assert run_dir.checkpoints.is_dir()
    assert run_dir.tensorboard.is_dir()
    assert run_dir.train_log.is_file()


def test_trainer_writes_best_and_last_checkpoints(monkeypatch) -> None:
    monkeypatch.setattr(checkpoint_module, "_git_sha", lambda: "abc123\n")
    monkeypatch.setattr(checkpoint_module, "_pip_freeze", lambda: "torch==test\n")
    run_dir = materialize_run_directory("pytest_trainer", seed=1)
    model = BiLSTMClassifier(BiLSTMConfig(k=4, d=2, num_classes=2, d_model=8, hidden_size=4))
    trainer = Trainer(model, config=TrainerConfig(epochs=1, amp=False), run_dir=run_dir)
    batches = [
        Batch(
            kpts=torch.randn(2, 5, 4, 2),
            lengths=torch.tensor([5, 4], dtype=torch.long),
            labels=torch.tensor([0, 1], dtype=torch.long),
        )
    ]

    state = trainer.fit(batches, batches)

    assert state.epoch == 1
    assert (run_dir.checkpoints / "best.pt").is_file()
    assert (run_dir.checkpoints / "last.pt").is_file()
    assert run_dir.train_log.read_text(encoding="utf-8").strip()


def test_vram_guard_halves_batch_and_enables_checkpointing_on_oom() -> None:
    calls: list[tuple[int, bool]] = []

    def step(batch_size: int, checkpointing: bool) -> str:
        calls.append((batch_size, checkpointing))
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return "ok"

    result = run_with_oom_retry(
        step,
        batch_size=16,
        profiling_path=PROJECT_ROOT / "runs" / "_pytest_vram" / "profiling.json",
    )

    assert result.value == "ok"
    assert result.batch_size == 8
    assert result.activation_checkpointing is True
    assert calls == [(16, False), (8, True)]


def test_vram_guard_writes_profile_after_second_oom() -> None:
    path = PROJECT_ROOT / "runs" / "_pytest_vram_fail" / "profiling.json"

    def step(batch_size: int, checkpointing: bool) -> str:
        raise RuntimeError("CUDA out of memory")

    try:
        run_with_oom_retry(step, batch_size=4, profiling_path=path)
    except RuntimeError:
        pass

    profile = json.loads(path.read_text(encoding="utf-8"))
    assert profile["reason"] == "oom_after_retry"


def test_transfer_helpers_replace_head_and_freeze_backbone() -> None:
    model = BiLSTMClassifier(BiLSTMConfig(k=4, d=2, num_classes=10, d_model=8, hidden_size=4))

    replace_classifier_head(model, 3)
    set_backbone_trainable(model, False)

    assert model.num_classes == 3
    assert model.head.out_features == 3
    assert all(param.requires_grad for name, param in model.named_parameters() if name.startswith("head."))
    assert not any(
        param.requires_grad for name, param in model.named_parameters() if not name.startswith("head.")
    )


def test_hpo_driver_writes_history() -> None:
    storage = PROJECT_ROOT / "runs" / "_pytest_hpo" / "optuna.db"
    history_path = PROJECT_ROOT / "runs" / "_pytest_hpo" / "hpo_history.csv"

    def objective(trial) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        return float(1.0 - x)

    history = run_hpo(
        objective,
        study_name="pytest_hpo",
        storage_path=storage,
        history_path=history_path,
        n_trials=2,
    )

    assert history_path.is_file()
    assert len(history) >= 2
    assert "value" in history.columns
