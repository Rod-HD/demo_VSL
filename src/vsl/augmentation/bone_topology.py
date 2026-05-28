"""Bone topology tables for supported keypoint schemas.

Validates: Requirements 4.1, 4.4.
Design: Component 4 Augmentation Pipeline - Bone-length perturbation.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["BoneEdge", "available_schemas", "get_bone_table"]


@dataclass(frozen=True, slots=True)
class BoneEdge:
    """A directed parent-child bone edge in schema-local keypoint indices."""

    parent: int
    child: int
    region: str = "body"


_HAND_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


def _offset_edges(edges: tuple[tuple[int, int], ...], offset: int, region: str) -> tuple[BoneEdge, ...]:
    return tuple(BoneEdge(a + offset, b + offset, region) for a, b in edges)


def _face_chain(offset: int, count: int) -> tuple[BoneEdge, ...]:
    if count < 2:
        return ()
    return tuple(BoneEdge(offset + i, offset + i + 1, "face") for i in range(count - 1))


_BALANCED_POSE = (
    BoneEdge(0, 1, "body"),
    BoneEdge(0, 2, "body"),
    BoneEdge(1, 3, "body"),
    BoneEdge(2, 4, "body"),
    BoneEdge(3, 5, "body"),
)

_MINIMAL_POSE = (
    BoneEdge(0, 1, "body"),
    BoneEdge(0, 2, "body"),
    BoneEdge(1, 3, "body"),
    BoneEdge(2, 4, "body"),
    BoneEdge(3, 5, "body"),
    BoneEdge(4, 6, "body"),
    BoneEdge(5, 7, "body"),
    BoneEdge(6, 8, "body"),
    BoneEdge(7, 9, "body"),
    BoneEdge(8, 10, "body"),
)

_MEDIAPIPE_POSE = tuple(BoneEdge(a, b, "body") for a, b in _HAND_EDGES[:16])
_MMPOSE_BODY = (
    BoneEdge(5, 7, "body"),
    BoneEdge(7, 9, "body"),
    BoneEdge(6, 8, "body"),
    BoneEdge(8, 10, "body"),
    BoneEdge(5, 6, "body"),
    BoneEdge(5, 11, "body"),
    BoneEdge(6, 12, "body"),
    BoneEdge(11, 12, "body"),
    BoneEdge(11, 13, "body"),
    BoneEdge(13, 15, "body"),
    BoneEdge(12, 14, "body"),
    BoneEdge(14, 16, "body"),
)

_TOPOLOGIES: dict[str, tuple[BoneEdge, ...]] = {
    "mediapipe_holistic_balanced": (
        *_BALANCED_POSE,
        *_offset_edges(_HAND_EDGES, 6, "left_hand"),
        *_offset_edges(_HAND_EDGES, 27, "right_hand"),
        *_face_chain(48, 32),
    ),
    "mediapipe_holistic_minimal": (
        *_MINIMAL_POSE,
        *_offset_edges(_HAND_EDGES, 11, "left_hand"),
        *_offset_edges(_HAND_EDGES, 32, "right_hand"),
        *_face_chain(53, 10),
    ),
    "mediapipe_holistic_full": (
        *_MEDIAPIPE_POSE,
        *_offset_edges(_HAND_EDGES, 33, "left_hand"),
        *_offset_edges(_HAND_EDGES, 54, "right_hand"),
        *_face_chain(75, 468),
    ),
    "mmpose_wholebody_balanced": (
        *_BALANCED_POSE,
        *_offset_edges(_HAND_EDGES, 6, "left_hand"),
        *_offset_edges(_HAND_EDGES, 27, "right_hand"),
        *_face_chain(48, 32),
    ),
    "mmpose_wholebody_minimal": (
        *_MINIMAL_POSE,
        *_offset_edges(_HAND_EDGES, 11, "left_hand"),
        *_offset_edges(_HAND_EDGES, 32, "right_hand"),
        *_face_chain(53, 10),
    ),
    "mmpose_wholebody_full": (
        *_MMPOSE_BODY,
        *_face_chain(23, 68),
        *_offset_edges(_HAND_EDGES, 91, "left_hand"),
        *_offset_edges(_HAND_EDGES, 112, "right_hand"),
    ),
}


def available_schemas() -> tuple[str, ...]:
    """Return schema names with configured bone tables."""
    return tuple(sorted(_TOPOLOGIES))


def get_bone_table(schema_name: str) -> tuple[BoneEdge, ...]:
    """Return the immutable bone table for ``schema_name``."""
    try:
        return _TOPOLOGIES[schema_name]
    except KeyError as exc:
        available = ", ".join(available_schemas())
        raise ValueError(f"Unsupported keypoint schema {schema_name!r}; available: {available}") from exc
