"""YAML config loader with OmegaConf merging, dotlist overrides, and Pydantic validation.

Implements the contract from `design.md` -> "Cross-cutting Concerns ->
Configuration System":

    Loader. `vsl.common.config.load_run(path) -> DictConfig` uses omegaconf
    to merge the root run YAML with referenced sub-configs. CLI overrides
    via dotlist are supported (e.g. `+training.lr=1e-4`).

    Resolved config dump. Before any work begins, the loader writes
    `runs/{run_id}/config.resolved.yaml`.

    Schema validation. Each sub-config has a Pydantic model; mismatches
    raise at load time with a path to the offending key.

The Pydantic schema in this module covers only the top-level run fields
(``run_id``, ``seed``, ...) because the per-stage schemas (training,
augmentation, splits, ...) are defined alongside their respective
components in later phases. Keeping the top-level schema permissive via
``model_config = {"extra": "allow"}`` lets phase-2 configs include
sub-config blocks before their dedicated Pydantic models exist.

Public API
----------
* ``load_run(path, dotlist=None)`` -> ``DictConfig``
* ``dump_resolved(cfg, run_dir)`` -> ``Path`` to the written YAML
* ``validate_run_config(cfg)`` -> ``RunConfig`` Pydantic model
* ``RunConfig`` - Pydantic model for the loose top-level schema
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .paths import assert_under_root


class RunConfig(BaseModel):
    """Loose Pydantic schema for the top-level run config.

    Only the universally required fields are validated here:

    * ``run_id`` - non-empty string identifier; becomes the run-directory
      name under ``runs/``.
    * ``seed`` - non-negative integer passed to :func:`vsl.common.seeding.seed_all`.

    All other keys (``training``, ``augmentation``, ``split``, ...) are
    accepted via ``extra="allow"`` and will be validated by the
    component-level Pydantic models defined in their respective phases.
    """

    model_config = ConfigDict(extra="allow")

    run_id: str = Field(..., min_length=1, description="Run directory name under runs/")
    seed: int = Field(..., ge=0, description="Master RNG seed for the run")


def load_run(
    path: Path | str,
    *,
    dotlist: list[str] | None = None,
) -> DictConfig:
    """Load a run YAML, apply dotlist overrides, validate, and return a resolved DictConfig.

    Parameters
    ----------
    path:
        Path to the root run YAML, typically under ``configs/runs/``.
        Must be absolute under the project root or resolvable to one.
    dotlist:
        Optional list of OmegaConf dotlist override strings, e.g.
        ``["training.lr=1e-4", "+model.dropout=0.2"]``. The leading ``+``
        is OmegaConf's "set new key" prefix; without it, overriding a
        previously absent key raises.

    Returns
    -------
    omegaconf.DictConfig
        Fully merged and resolved config. Variable interpolations
        (``${other.key}``) are resolved at this point.

    Raises
    ------
    FileNotFoundError
        ``path`` does not exist.
    pydantic.ValidationError
        The merged config does not satisfy :class:`RunConfig`.
    """
    config_path = assert_under_root(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    base = OmegaConf.load(config_path)
    if not isinstance(base, DictConfig):
        raise TypeError(
            f"Top-level config must be a mapping, got {type(base).__name__} at {config_path}"
        )

    if dotlist:
        # The design example uses Hydra-style overrides like
        # `+training.lr=1e-4`. OmegaConf.from_dotlist itself does not parse
        # the leading `+`/`~` prefix - those are Hydra conventions. We
        # strip them here because OmegaConf.merge already creates new keys
        # by default, which is what `+` would request, and removing the
        # prefix lets `from_dotlist` parse the key path normally.
        cleaned = [_strip_hydra_prefix(item) for item in dotlist]
        overrides = OmegaConf.from_dotlist(cleaned)
        merged = OmegaConf.merge(base, overrides)
        if not isinstance(merged, DictConfig):  # pragma: no cover - defensive
            raise TypeError("OmegaConf.merge produced a non-mapping result")
        cfg = merged
    else:
        cfg = base

    # Resolve `${...}` interpolations in place so downstream code receives a
    # config where every value is concrete.
    OmegaConf.resolve(cfg)

    # Pydantic validation of the loose top-level schema. We do not replace
    # the OmegaConf object with the Pydantic instance because the rest of
    # the pipeline expects DictConfig (with attribute access and
    # interpolation support); validation here just raises early on the
    # required fields.
    validate_run_config(cfg)

    return cfg


def validate_run_config(cfg: DictConfig | dict[str, Any]) -> RunConfig:
    """Validate ``cfg`` against :class:`RunConfig` and return the Pydantic model.

    Accepts either a raw ``dict`` or an ``OmegaConf`` ``DictConfig``;
    in the latter case the value is converted via
    ``OmegaConf.to_container(resolve=True)`` so Pydantic sees plain Python
    primitives (and not OmegaConf-specific node types).
    """
    if isinstance(cfg, DictConfig):
        container = OmegaConf.to_container(cfg, resolve=True)
    else:
        container = cfg

    if not isinstance(container, dict):
        raise TypeError(
            f"Run config must be a mapping at the top level, got {type(container).__name__}"
        )

    try:
        return RunConfig.model_validate(container)
    except ValidationError as exc:
        # Re-raise with the original error so the caller sees pydantic's
        # detailed per-field path; we don't wrap it because pydantic's
        # default str() already names the offending key path.
        raise exc


def dump_resolved(cfg: DictConfig | ListConfig, run_dir: Path | str) -> Path:
    """Write the fully resolved config to ``{run_dir}/config.resolved.yaml``.

    The directory is created if missing; the path is asserted to live under
    ``PROJECT_ROOT`` (Requirement 11.6). Returns the resolved file path.
    """
    target_dir = assert_under_root(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / "config.resolved.yaml"

    # `resolve=True` collapses interpolations one more time in case the
    # caller skipped the resolve in `load_run`. `sort_keys=False` preserves
    # the user's authored ordering, which is friendlier when diffing
    # `config.resolved.yaml` across runs.
    yaml_text = OmegaConf.to_yaml(cfg, resolve=True, sort_keys=False)
    target_file.write_text(yaml_text, encoding="utf-8")
    return target_file


def _strip_hydra_prefix(item: str) -> str:
    """Strip Hydra-style ``+`` / ``~`` prefixes from a dotlist override.

    OmegaConf.merge already adds previously absent keys, so the ``+`` prefix
    is purely cosmetic at this layer; we strip it so `from_dotlist` can
    parse the key path. ``~key`` (Hydra "remove key") is not supported; we
    raise so the caller knows the override was a no-op rather than silently
    ignoring it.
    """
    if not item:
        return item
    if item.startswith("~"):
        raise ValueError(
            f"Removal-style dotlist overrides ('~key') are not supported here: {item!r}"
        )
    if item[0] in {"+", "++"[:1]}:  # leading '+'
        return item[1:]
    return item


__all__ = [
    "RunConfig",
    "load_run",
    "validate_run_config",
    "dump_resolved",
]
