"""Minimal supervised trainer for sign classifiers.

Validates: Requirements 6.2, 6.4, 6.6.
Design: Component 7 Training - Trainer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor, nn

from vsl.models import SignClassifier
from vsl.training.checkpoint import RunDirectory

__all__ = ["Batch", "Trainer", "TrainerConfig", "TrainerState"]


@dataclass(frozen=True, slots=True)
class Batch:
    kpts: Tensor
    lengths: Tensor
    labels: Tensor


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    epochs: int = 1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_accum_steps: int = 1
    amp: bool = True
    early_stopping_patience: int = 10


@dataclass(frozen=True, slots=True)
class TrainerState:
    epoch: int
    best_val_macro_f1: float
    global_step: int


class Trainer:
    """Small but real trainer with checkpoint and JSONL logging."""

    def __init__(
        self,
        model: SignClassifier,
        *,
        config: TrainerConfig,
        run_dir: RunDirectory,
        device: str | torch.device = "cpu",
    ) -> None:
        if config.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if config.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        self.model = model.to(device)
        self.config = config
        self.run_dir = run_dir
        self.device = torch.device(device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.epochs)
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.amp and self.device.type == "cuda")
        self.state = TrainerState(epoch=0, best_val_macro_f1=float("-inf"), global_step=0)

    def fit(self, train_batches: Iterable[Batch], val_batches: Iterable[Batch] | None = None) -> TrainerState:
        stale_epochs = 0
        best = self.state.best_val_macro_f1
        global_step = self.state.global_step
        for epoch in range(1, self.config.epochs + 1):
            train_loss, global_step = self._train_epoch(train_batches, epoch, global_step)
            val_score = self.evaluate(val_batches) if val_batches is not None else -train_loss
            self._write_event({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_score})
            self._save_checkpoint("last.pt", epoch=epoch, val_macro_f1=val_score, global_step=global_step)
            if val_score > best:
                best = val_score
                stale_epochs = 0
                self._save_checkpoint("best.pt", epoch=epoch, val_macro_f1=val_score, global_step=global_step)
            else:
                stale_epochs += 1
            self.scheduler.step()
            if stale_epochs >= self.config.early_stopping_patience:
                break
        self.state = TrainerState(epoch=epoch, best_val_macro_f1=best, global_step=global_step)
        return self.state

    def evaluate(self, batches: Iterable[Batch] | None) -> float:
        if batches is None:
            return 0.0
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in batches:
                batch = self._to_device(batch)
                logits = self.model(batch.kpts, batch.lengths)
                pred = logits.argmax(dim=1)
                correct += int((pred == batch.labels).sum().item())
                total += int(batch.labels.numel())
        self.model.train()
        return float(correct / total) if total else 0.0

    def _train_epoch(
        self, train_batches: Iterable[Batch], epoch: int, global_step: int
    ) -> tuple[float, int]:
        self.model.train()
        total_loss = 0.0
        steps = 0
        self.optimizer.zero_grad(set_to_none=True)
        for step_idx, raw_batch in enumerate(train_batches, start=1):
            batch = self._to_device(raw_batch)
            with torch.cuda.amp.autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(batch.kpts, batch.lengths)
                loss = self.criterion(logits, batch.labels) / self.config.grad_accum_steps
            self.scaler.scale(loss).backward()
            if step_idx % self.config.grad_accum_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            global_step += 1
            steps += 1
            total_loss += float(loss.detach().cpu()) * self.config.grad_accum_steps
            self._write_event({"epoch": epoch, "step": global_step, "loss": total_loss / steps})
        return total_loss / max(1, steps), global_step

    def _to_device(self, batch: Batch) -> Batch:
        return Batch(
            kpts=batch.kpts.to(self.device),
            lengths=batch.lengths.to(self.device),
            labels=batch.labels.to(self.device),
        )

    def _save_checkpoint(self, name: str, *, epoch: int, val_macro_f1: float, global_step: int) -> Path:
        path = self.run_dir.checkpoints / name
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": int(epoch),
                "val_macro_f1": float(val_macro_f1),
                "global_step": int(global_step),
            },
            path,
        )
        return path

    def _write_event(self, event: dict[str, object]) -> None:
        with self.run_dir.train_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
