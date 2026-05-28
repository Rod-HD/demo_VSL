"""Keypoint augmentation pipeline."""

from vsl.augmentation.base import Transform, clone_sequence
from vsl.augmentation.bone_topology import BoneEdge, available_schemas, get_bone_table
from vsl.augmentation.pipeline import (
    AugmentedArtifact,
    augment_sequence,
    build_transforms,
    compute_class_multipliers,
    effective_sample_count,
    run_augmentation_pipeline,
    write_augmented_sequence,
)
from vsl.augmentation.transforms import (
    BoneLengthPerturbation,
    GaussianCoordNoise,
    SpeedScaling,
    TemporalJitter,
    build_transform,
)
from vsl.augmentation.validators import assert_label_invariant

__all__ = [
    "AugmentedArtifact",
    "BoneEdge",
    "BoneLengthPerturbation",
    "GaussianCoordNoise",
    "SpeedScaling",
    "TemporalJitter",
    "Transform",
    "assert_label_invariant",
    "augment_sequence",
    "available_schemas",
    "build_transform",
    "build_transforms",
    "clone_sequence",
    "compute_class_multipliers",
    "effective_sample_count",
    "get_bone_table",
    "run_augmentation_pipeline",
    "write_augmented_sequence",
]
