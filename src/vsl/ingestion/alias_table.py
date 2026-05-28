"""Label alias table for the External Ingestion Pipeline.

This module loads ``configs/ingestion/alias_table.yaml`` and exposes a
:class:`AliasTable` that maps **external** dataset labels (Multi-VSL, VSL400,
VOYA_VSL, QIPEDC) onto the canonical 546-class Nam-dialect target vocabulary.

The matching contract reuses the curation pipeline's normalization function
(:func:`vsl.curation.normalize.normalize_label`) so that an alias-table key
written as ``"xin chao"`` matches an external label appearing as
``"  XIN CHAO\\n"`` or even an NFD-decomposed ``"xin chao"`` after the same
NFC-strip-collapse-ASCII-lowercase pipeline (see design Component 1
"Vietnamese label normalization edge cases" and Component 2 "Label alias
table").

YAML format
-----------

The YAML file is a single mapping that mixes key/value alias entries with a
reserved ``unmapped`` block describing the policy applied to external samples
that have no entry in the table::

    # external_label : nam_canonical_label
    "xin chao": "xin chào"
    "cam on": "cảm ơn"
    "tam biet": "tạm biệt"
    unmapped:
      policy: drop      # or `quarantine`

The reserved key ``unmapped`` is **not** treated as an alias; it is consumed
to populate :attr:`AliasTable.policy`. Every other key is normalized via
:func:`normalize_label` and registered in the lookup table.

Public API
----------

* :class:`UnmappedPolicy` - the literal ``"drop" | "quarantine"`` enum.
* :class:`AliasTable` - dataclass wrapping the normalized lookup and policy,
  with :meth:`AliasTable.lookup` performing the same key normalization on
  any inbound external label string.
* :func:`load_alias_table` - parse a YAML file path into an
  :class:`AliasTable`. Optionally validates that every value lives in a
  caller-supplied canonical vocabulary set.

Validates: Requirements 2.2, 2.3.
Design: Component 2 External Ingestion Pipeline - Label alias table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Mapping, Optional

import yaml

from vsl.curation.normalize import normalize_label

__all__ = [
    "UnmappedPolicy",
    "AliasTable",
    "load_alias_table",
    "RESERVED_UNMAPPED_KEY",
    "DEFAULT_UNMAPPED_POLICY",
    "VALID_UNMAPPED_POLICIES",
]


#: The literal type for the unmapped-label policy. Mirrors the design's
#: `policy: drop | quarantine` block.
UnmappedPolicy = Literal["drop", "quarantine"]

#: Reserved YAML mapping key consumed by :func:`load_alias_table` to read the
#: unmapped-label policy. Kept as a module constant so that callers can
#: safely build alias tables in code without colliding with the reserved key.
RESERVED_UNMAPPED_KEY: str = "unmapped"

#: Default policy when the YAML omits an ``unmapped`` block. The design
#: choice is ``drop`` because Requirement 2.3 says "exclude the sample from
#: the merged manifest and record the exclusion reason" - quarantining is a
#: stricter audit mode the operator opts into.
DEFAULT_UNMAPPED_POLICY: UnmappedPolicy = "drop"

#: Frozen set of valid policy strings. Used to validate the YAML at load
#: time and surfaced for callers that need to enumerate the allowed values.
VALID_UNMAPPED_POLICIES: frozenset[str] = frozenset({"drop", "quarantine"})


@dataclass(frozen=True, slots=True)
class AliasTable:
    """Immutable mapping from normalized external label to canonical label.

    Attributes
    ----------
    mapping:
        Lookup keyed by the **normalized** form of the external label and
        valued by the canonical (Nam-dialect) label string. Keys are stored
        already normalized so that :meth:`lookup` only needs to normalize
        the inbound argument once.
    policy:
        What to do with an external sample whose label has no entry in
        :attr:`mapping`. ``"drop"`` excludes the sample from the merged
        manifest with an exclusion reason; ``"quarantine"`` routes the sample
        to a hold-back report for human review. Both behaviours are
        implemented downstream in the ingestion pipeline; this dataclass
        only carries the configured choice.
    source_path:
        Optional path to the YAML file the table was loaded from. Used in
        error messages and in the merged-manifest audit log so that an
        operator can trace a mapping decision back to its source file.

    Notes
    -----
    The dataclass is :class:`frozen <dataclasses.dataclass>` so that the
    ingestion pipeline can safely share a single :class:`AliasTable`
    instance across multiple adapters without worrying about accidental
    mutation. The ``mapping`` is exposed as a plain ``dict`` for ergonomic
    access; callers that need stronger immutability can wrap it in
    :class:`types.MappingProxyType` themselves.
    """

    mapping: dict[str, str] = field(default_factory=dict)
    policy: UnmappedPolicy = DEFAULT_UNMAPPED_POLICY
    source_path: Optional[Path] = None

    def __post_init__(self) -> None:
        # Validate the policy at construction time so that downstream code
        # can rely on `policy` being one of the literal values.
        if self.policy not in VALID_UNMAPPED_POLICIES:
            raise ValueError(
                f"AliasTable.policy must be one of {sorted(VALID_UNMAPPED_POLICIES)!r}, "
                f"got {self.policy!r}"
            )

    def lookup(self, external_label: str) -> Optional[str]:
        """Return the canonical label for ``external_label`` or ``None``.

        The inbound string is run through
        :func:`vsl.curation.normalize.normalize_label` before the lookup so
        that a YAML key such as ``"xin chao"`` matches an external label
        appearing as ``"  XIN CHAO\\n"``. ``None`` indicates the label is
        unmapped; the caller decides whether to drop or quarantine the
        sample based on :attr:`policy`.

        Parameters
        ----------
        external_label:
            The raw label string from the external dataset.

        Returns
        -------
        Optional[str]
            The canonical Nam-dialect label, or ``None`` if no entry exists.

        Raises
        ------
        TypeError
            Propagated from :func:`normalize_label` if ``external_label``
            is not a ``str``. Callers must coerce missing values upstream.
        """
        normalized = normalize_label(external_label)
        return self.mapping.get(normalized)

    def __contains__(self, external_label: str) -> bool:
        """Return ``True`` iff :meth:`lookup` would return a non-``None`` value."""
        return self.lookup(external_label) is not None

    def __len__(self) -> int:
        """Number of registered alias entries (excluding the reserved policy block)."""
        return len(self.mapping)


def _coerce_unmapped_block(raw: object, source: Path | None) -> UnmappedPolicy:
    """Read an ``unmapped`` block from raw YAML and return the policy literal.

    Accepts either a mapping with a ``policy`` key or a bare string
    ``"drop"`` / ``"quarantine"``. The bare-string form is a convenience for
    operators who omit the nested mapping; the design example uses the
    nested mapping form, which we treat as canonical.
    """
    if isinstance(raw, str):
        policy = raw
    elif isinstance(raw, Mapping):
        if "policy" not in raw:
            raise ValueError(
                f"alias_table {source or '<inline>'}: 'unmapped' block must contain "
                "a 'policy' key, got keys "
                f"{sorted(raw.keys())!r}"
            )
        policy = raw["policy"]
        if not isinstance(policy, str):
            raise ValueError(
                f"alias_table {source or '<inline>'}: 'unmapped.policy' must be a "
                f"string, got {type(policy).__name__}"
            )
    else:
        raise ValueError(
            f"alias_table {source or '<inline>'}: 'unmapped' block must be a mapping "
            f"with a 'policy' key or a bare policy string, got {type(raw).__name__}"
        )

    if policy not in VALID_UNMAPPED_POLICIES:
        raise ValueError(
            f"alias_table {source or '<inline>'}: 'unmapped.policy' must be one of "
            f"{sorted(VALID_UNMAPPED_POLICIES)!r}, got {policy!r}"
        )
    return policy  # type: ignore[return-value]


def _build_mapping(
    raw_entries: Iterable[tuple[object, object]],
    source: Path | None,
    allowed_canonical: Optional[frozenset[str] | set[str]],
) -> dict[str, str]:
    """Normalize keys and validate values for an alias table.

    Parameters
    ----------
    raw_entries:
        Iterable of ``(external_label, canonical_label)`` pairs straight from
        the parsed YAML mapping.
    source:
        Optional file path used in error messages.
    allowed_canonical:
        Optional set of canonical labels to validate values against. When
        provided, every YAML value must already be a member; this catches
        typos in the alias table before the merged manifest goes downstream.
    """
    mapping: dict[str, str] = {}
    for raw_key, raw_value in raw_entries:
        if not isinstance(raw_key, str):
            raise ValueError(
                f"alias_table {source or '<inline>'}: external label keys must be "
                f"strings, got {type(raw_key).__name__} ({raw_key!r})"
            )
        if not isinstance(raw_value, str):
            raise ValueError(
                f"alias_table {source or '<inline>'}: canonical label values must "
                f"be strings, got {type(raw_value).__name__} for key {raw_key!r}"
            )

        normalized_key = normalize_label(raw_key)
        if normalized_key == "":
            raise ValueError(
                f"alias_table {source or '<inline>'}: external label {raw_key!r} "
                "normalizes to the empty string and cannot be used as an alias key"
            )
        if normalized_key in mapping and mapping[normalized_key] != raw_value:
            # Two distinct YAML keys normalize to the same canonical form but
            # disagree on the target. Surface this as a hard error rather
            # than silently picking the last write.
            raise ValueError(
                f"alias_table {source or '<inline>'}: external label {raw_key!r} "
                f"normalizes to {normalized_key!r}, which is already mapped to "
                f"{mapping[normalized_key]!r} (conflicting target {raw_value!r})"
            )

        if allowed_canonical is not None and raw_value not in allowed_canonical:
            raise ValueError(
                f"alias_table {source or '<inline>'}: canonical label {raw_value!r} "
                f"for external label {raw_key!r} is not in the allowed canonical set"
            )

        mapping[normalized_key] = raw_value
    return mapping


def load_alias_table(
    path: str | Path,
    *,
    allowed_canonical: Optional[frozenset[str] | set[str]] = None,
) -> AliasTable:
    """Load an :class:`AliasTable` from a YAML file at ``path``.

    The YAML file is read with :func:`yaml.safe_load`. The reserved key
    ``unmapped`` populates :attr:`AliasTable.policy`; every other key/value
    pair is registered in :attr:`AliasTable.mapping` after normalizing the
    key via :func:`vsl.curation.normalize.normalize_label`.

    Parameters
    ----------
    path:
        Filesystem path to the YAML alias table. Resolved to an absolute
        :class:`pathlib.Path` for downstream audit logging.
    allowed_canonical:
        Optional set of canonical Nam-dialect labels. When provided, every
        YAML value must be a member; otherwise a :class:`ValueError` is
        raised pointing at the offending entry. This is the validation hook
        the curation manifest's vocabulary feeds into.

    Returns
    -------
    AliasTable
        An immutable, fully-validated alias table. The ``policy`` defaults
        to :data:`DEFAULT_UNMAPPED_POLICY` (``"drop"``) when the YAML omits
        the ``unmapped`` block.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the YAML root is not a mapping, if any key/value is not a string,
        if two keys collide on a normalized form with disagreeing targets,
        if the ``unmapped`` block is malformed, or if a value is missing
        from ``allowed_canonical``.
    """
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"alias_table YAML not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        # Empty YAML file is a valid (but empty) alias table; the operator
        # is opting in to the default drop policy with no aliases.
        return AliasTable(mapping={}, policy=DEFAULT_UNMAPPED_POLICY, source_path=resolved)

    if not isinstance(raw, Mapping):
        raise ValueError(
            f"alias_table {resolved}: top-level YAML must be a mapping, "
            f"got {type(raw).__name__}"
        )

    # Pull the reserved policy block out before iterating the alias entries.
    policy: UnmappedPolicy = DEFAULT_UNMAPPED_POLICY
    alias_pairs: list[tuple[object, object]] = []
    for key, value in raw.items():
        if key == RESERVED_UNMAPPED_KEY:
            policy = _coerce_unmapped_block(value, resolved)
            continue
        alias_pairs.append((key, value))

    mapping = _build_mapping(alias_pairs, resolved, allowed_canonical)
    return AliasTable(mapping=mapping, policy=policy, source_path=resolved)
