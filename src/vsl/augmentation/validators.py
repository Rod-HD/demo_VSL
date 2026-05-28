"""Configuration validators for semantic-safe augmentation.

Validates: Requirements 4.3.
Design: Component 4 Augmentation Pipeline - Anti-flip validator.
"""

from __future__ import annotations

from typing import Any

__all__ = ["assert_label_invariant"]


_FORBIDDEN_KEYS = frozenset({"horizontal_flip", "mirror", "rotate_arbitrary"})


def assert_label_invariant(transform_cfg: Any) -> None:
    """Reject transform configs that can corrupt left/right sign semantics."""
    offenders = list(_find_forbidden_enabled(transform_cfg))
    if offenders:
        joined = ", ".join(offenders)
        raise ValueError(
            "Forbidden label-corrupting augmentation enabled: "
            f"{joined}. Disable horizontal flip, mirror, and arbitrary rotation transforms."
        )


def _find_forbidden_enabled(value: Any, path: str = "$") -> list[str]:
    offenders: list[str] = []
    if isinstance(value, dict):
        name = str(value.get("name", "")).lower()
        enabled = bool(value.get("enabled", True))
        if enabled and name in _FORBIDDEN_KEYS:
            offenders.append(f"{path}.name={name}")
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if str(key).lower() in _FORBIDDEN_KEYS and bool(child):
                offenders.append(child_path)
            offenders.extend(_find_forbidden_enabled(child, child_path))
    elif isinstance(value, list | tuple):
        for idx, child in enumerate(value):
            offenders.extend(_find_forbidden_enabled(child, f"{path}[{idx}]"))
    return offenders
