"""CLI driver for model training.

Validates: Requirements 6.2, 6.6.
Design: Component 7 Training - Trainer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vsl.common.config import load_run  # noqa: E402
from vsl.common.paths import PROJECT_ROOT, assert_under_root  # noqa: E402
from vsl.common.seeding import seed_all  # noqa: E402
from vsl.eval import append_benchmark_row, macro_f1, per_class_report, top_k_accuracy  # noqa: E402
from vsl.models import BiLSTMClassifier, BiLSTMConfig, STGCNClassifier, STGCNConfig, TransformerClassifier, TransformerConfig  # noqa: E402
from vsl.training import Batch, KeypointDatasetConfig, Trainer, TrainerConfig, make_dataloaders, materialize_run_directory  # noqa: E402


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_train.py", description="Train a sign classifier.")
    parser.add_argument("--config", required=True, help="Run YAML path.")
    parser.add_argument("--dry-run", action="store_true", help="Materialize run dir and instantiate model only.")
    parser.add_argument("overrides", nargs="*", help="Optional OmegaConf dotlist overrides.")
    return parser


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return assert_under_root(path)


def _build_model(model_cfg: Any):
    arch = str(OmegaConf.select(model_cfg, "architecture", default="bilstm"))
    k = int(OmegaConf.select(model_cfg, "k"))
    d = int(OmegaConf.select(model_cfg, "d"))
    num_classes = int(OmegaConf.select(model_cfg, "num_classes", default=546))
    if arch == "bilstm":
        return BiLSTMClassifier(
            BiLSTMConfig(
                k=k,
                d=d,
                num_classes=num_classes,
                d_model=int(OmegaConf.select(model_cfg, "d_model", default=320)),
                hidden_size=int(OmegaConf.select(model_cfg, "hidden_size", default=256)),
                num_layers=int(OmegaConf.select(model_cfg, "num_layers", default=2)),
                dropout=float(OmegaConf.select(model_cfg, "dropout", default=0.1)),
            )
        )
    if arch == "transformer":
        return TransformerClassifier(
            TransformerConfig(
                k=k,
                d=d,
                num_classes=num_classes,
                d_model=int(OmegaConf.select(model_cfg, "d_model", default=320)),
                num_layers=int(OmegaConf.select(model_cfg, "num_layers", default=4)),
                nhead=int(OmegaConf.select(model_cfg, "nhead", default=8)),
                dim_feedforward=int(OmegaConf.select(model_cfg, "dim_feedforward", default=1024)),
                dropout=float(OmegaConf.select(model_cfg, "dropout", default=0.1)),
            )
        )
    if arch == "stgcn":
        channels = tuple(int(x) for x in OmegaConf.select(model_cfg, "channels", default=[64, 64, 128, 256]))
        return STGCNClassifier(
            STGCNConfig(
                k=k,
                d=d,
                schema_name=str(OmegaConf.select(model_cfg, "schema_name")),
                num_classes=num_classes,
                channels=channels,  # type: ignore[arg-type]
                temporal_kernel=int(OmegaConf.select(model_cfg, "temporal_kernel", default=9)),
                dropout=float(OmegaConf.select(model_cfg, "dropout", default=0.1)),
            )
        )
    raise ValueError(f"Unsupported model architecture {arch!r}")


def _synthetic_batches(k: int, d: int, num_classes: int) -> list[Batch]:
    return [
        Batch(
            kpts=torch.randn(2, 30, k, d),
            lengths=torch.tensor([30, 24], dtype=torch.long),
            labels=torch.tensor([0, min(1, num_classes - 1)], dtype=torch.long),
        )
    ]


def _build_data_config(cfg: Any) -> KeypointDatasetConfig | None:
    data_cfg = OmegaConf.select(cfg, "data")
    if data_cfg is None:
        return None
    return KeypointDatasetConfig(
        manifest_path=_resolve_path(OmegaConf.select(data_cfg, "manifest_path")),
        split_path=_resolve_path(OmegaConf.select(data_cfg, "split_path")),
        backend=str(OmegaConf.select(data_cfg, "backend")),
        batch_size=int(OmegaConf.select(cfg, "training.batch_size", default=16)),
        target_frames=int(OmegaConf.select(data_cfg, "target_frames", default=30)),
        num_workers=int(OmegaConf.select(data_cfg, "num_workers", default=0)),
        shuffle_train=bool(OmegaConf.select(data_cfg, "shuffle_train", default=True)),
        keypoint_root=_resolve_path(OmegaConf.select(data_cfg, "keypoint_root", default="data/keypoints")),
    )


def _select_device(cfg: Any) -> torch.device:
    requested = str(OmegaConf.select(cfg, "training.device", default="auto")).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _collect_logits(model: torch.nn.Module, batches: Any, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in batches:
            kpts = batch.kpts.to(device)
            lengths = batch.lengths.to(device)
            out = model(kpts, lengths)
            logits.append(out.detach().cpu().numpy())
            labels.append(batch.labels.detach().cpu().numpy())
    model.train()
    if not logits:
        return np.empty((0, int(getattr(model, "num_classes", 0))), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(logits, axis=0), np.concatenate(labels, axis=0).astype(np.int64)


def _write_real_run_outputs(
    *,
    cfg: Any,
    model: torch.nn.Module,
    run_dir: Any,
    test_batches: Any,
    device: torch.device,
) -> dict[str, float]:
    logits, labels = _collect_logits(model, test_batches, device)
    preds = logits.argmax(axis=1) if len(labels) else np.empty((0,), dtype=np.int64)
    num_classes = int(getattr(model, "num_classes"))
    metrics = {
        "top1": top_k_accuracy(logits, labels, 1),
        "top5": top_k_accuracy(logits, labels, 5),
        "macro_f1": macro_f1(preds, labels, num_classes),
    }
    (run_dir.root / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    np.save(run_dir.root / "test_logits.npy", logits)
    np.save(run_dir.root / "test_labels.npy", labels)
    per_class_report(preds, labels, num_classes).to_csv(
        run_dir.root / "per_class_report.csv", index=False
    )

    data_cfg = OmegaConf.select(cfg, "data")
    benchmark_cfg = OmegaConf.to_container(
        OmegaConf.select(cfg, "benchmark", default={}), resolve=True
    )
    row = dict(benchmark_cfg) if isinstance(benchmark_cfg, dict) else {}
    row.update(metrics)
    row.setdefault("extractor", str(OmegaConf.select(data_cfg, "backend", default="unknown")))
    row.setdefault("architecture", str(OmegaConf.select(cfg, "model.architecture", default="unknown")))
    row["seed"] = int(cfg["seed"])
    row["params"] = int(sum(param.numel() for param in model.parameters()))
    row["mobile_compatible"] = bool(getattr(model, "mobile_compatible", False) is True)
    row["run_id"] = str(cfg["run_id"])
    row["git_sha"] = (run_dir.root / "git_sha.txt").read_text(encoding="utf-8").strip()
    if device.type == "cuda":
        row["vram_peak_gb"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    else:
        row["vram_peak_gb"] = 0.0
    row.setdefault("cpu_latency_ms", None)
    append_benchmark_row(
        _resolve_path(OmegaConf.select(cfg, "benchmark_path", default="runs/benchmark.csv")),
        row,
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    try:
        cfg = load_run(config_path, dotlist=list(args.overrides))
        seed_all(int(cfg["seed"]))
        run_dir = materialize_run_directory(str(cfg["run_id"]), seed=int(cfg["seed"]), config=cfg)
        model = _build_model(cfg["model"])
        data_config = _build_data_config(cfg)
        if args.dry_run:
            print(f"run_dir: {run_dir.root}")
            print(f"model: {model.__class__.__name__}")
            print(f"num_classes: {model.num_classes}")
            if data_config is not None:
                print(f"data_manifest: {data_config.manifest_path}")
                print(f"split_manifest: {data_config.split_path}")
                print(f"backend: {data_config.backend}")
            return 0
        trainer_cfg = TrainerConfig(
            epochs=int(OmegaConf.select(cfg, "training.epochs", default=1)),
            lr=float(OmegaConf.select(cfg, "training.lr", default=3e-4)),
            weight_decay=float(OmegaConf.select(cfg, "training.weight_decay", default=1e-4)),
            grad_accum_steps=int(OmegaConf.select(cfg, "training.grad_accum_steps", default=1)),
            amp=bool(OmegaConf.select(cfg, "training.amp", default=True)),
            early_stopping_patience=int(OmegaConf.select(cfg, "training.early_stopping_patience", default=10)),
        )
        device = _select_device(cfg)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if data_config is None:
            batches = _synthetic_batches(
                int(OmegaConf.select(cfg, "model.k")),
                int(OmegaConf.select(cfg, "model.d")),
                int(OmegaConf.select(cfg, "model.num_classes", default=546)),
            )
            state = Trainer(model, config=trainer_cfg, run_dir=run_dir, device=device).fit(batches, batches)
            metrics = {"top1": state.best_val_macro_f1, "top5": state.best_val_macro_f1, "macro_f1": state.best_val_macro_f1}
        else:
            loaders = make_dataloaders(data_config)
            state = Trainer(model, config=trainer_cfg, run_dir=run_dir, device=device).fit(
                loaders["train"], loaders["val"]
            )
            metrics = _write_real_run_outputs(
                cfg=cfg,
                model=model,
                run_dir=run_dir,
                test_batches=loaders["test"],
                device=device,
            )
        print(f"completed_epoch: {state.epoch}")
        print(f"best_val_macro_f1: {state.best_val_macro_f1:.6f}")
        print(f"test_top1: {metrics['top1']:.6f}")
        print(f"test_top5: {metrics['top5']:.6f}")
        print(f"test_macro_f1: {metrics['macro_f1']:.6f}")
        return 0
    except Exception as exc:
        sys.stderr.write(f"ERROR: training failed: {type(exc).__name__}: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
