"""Training utilities."""

from vsl.training.checkpoint import RunDirectory, materialize_run_directory
from vsl.training.data import (
    KeypointDataset,
    KeypointDatasetConfig,
    collate_keypoint_batches,
    load_training_frames,
    make_dataloaders,
    resample_keypoints,
)
from vsl.training.hpo import run_hpo
from vsl.training.trainer import Batch, Trainer, TrainerConfig, TrainerState
from vsl.training.transfer import (
    FreezeSchedule,
    load_pretrained_backbone,
    replace_classifier_head,
    set_backbone_trainable,
)
from vsl.training.vram_guard import VRAMGuardResult, is_oom_error, run_with_oom_retry

__all__ = [
    "Batch",
    "FreezeSchedule",
    "KeypointDataset",
    "KeypointDatasetConfig",
    "RunDirectory",
    "Trainer",
    "TrainerConfig",
    "TrainerState",
    "VRAMGuardResult",
    "collate_keypoint_batches",
    "is_oom_error",
    "load_training_frames",
    "load_pretrained_backbone",
    "make_dataloaders",
    "materialize_run_directory",
    "resample_keypoints",
    "replace_classifier_head",
    "run_hpo",
    "run_with_oom_retry",
    "set_backbone_trainable",
]
