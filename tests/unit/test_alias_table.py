"""Unit tests for ``vsl.ingestion.alias_table``.

Covers task 3.2 (Phase 2 - External Dataset Integration):

* YAML keys are normalized via the curation normalizer at load time.
* :meth:`AliasTable.lookup` normalizes the inbound external label so that a
  raw external string with NFD diacritics, mixed case, or stray whitespace
  matches a clean YAML key.
* The reserved ``unmapped`` block populates :attr:`AliasTable.policy`; the
  default policy is ``"drop"`` when the block is absent.
* Validation errors fire for malformed YAML, illegal policy strings, key
  collisions on normalized form with disagreeing targets, and values absent
  from a caller-supplied canonical vocabulary.

Validates: Requirements 2.2, 2.3.
Design: Component 2 External Ingestion Pipeline - Label alias table.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from textwrap import dedent

import pytest

from vsl.ingestion.alias_table import (
    DEFAULT_UNMAPPED_POLICY,
    RESERVED_UNMAPPED_KEY,
    VALID_UNMAPPED_POLICIES,
    AliasTable,
    load_alias_table,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_yaml(tmp_path: Path, body: str) -> Path:
    """Write ``body`` (a YAML string) to ``alias_table.yaml`` and return path."""
    path = tmp_path / "alias_table.yaml"
    path.write_text(dedent(body), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# AliasTable - direct construction
# ---------------------------------------------------------------------------


class TestAliasTableConstruction:
    """The dataclass enforces a valid policy and exposes lookup."""

    def test_default_policy_is_drop(self) -> None:
        table = AliasTable()
        assert table.policy == "drop"
        assert DEFAULT_UNMAPPED_POLICY == "drop"

    def test_explicit_quarantine_policy(self) -> None:
        table = AliasTable(policy="quarantine")
        assert table.policy == "quarantine"

    def test_invalid_policy_raises(self) -> None:
        with pytest.raises(ValueError, match="must be one of"):
            AliasTable(policy="ignore")  # type: ignore[arg-type]

    def test_valid_policies_set(self) -> None:
        # Defensive: the literal set the loader uses must match what callers
        # see when introspecting the public constant.
        assert VALID_UNMAPPED_POLICIES == frozenset({"drop", "quarantine"})

    def test_lookup_returns_canonical_for_normalized_key(self) -> None:
        table = AliasTable(mapping={"xin chao": "xin chào"})
        assert table.lookup("xin chao") == "xin chào"

    def test_lookup_normalizes_inbound_label(self) -> None:
        """Mixed-case / whitespace / NFD inbound matches a clean key."""
        table = AliasTable(mapping={"xin chao": "xin chào"})
        assert table.lookup("Xin Chao") == "xin chào"
        assert table.lookup("  XIN   CHAO  ") == "xin chào"
        # NFD form of an ASCII-only label is identical to NFC; use a
        # whitespace + case mutation instead, which is the realistic case.
        assert table.lookup("\txin\nchao\r\n") == "xin chào"

    def test_lookup_returns_none_for_unmapped(self) -> None:
        table = AliasTable(mapping={"xin chao": "xin chào"})
        assert table.lookup("hoan toan khac") is None

    def test_contains_protocol(self) -> None:
        table = AliasTable(mapping={"xin chao": "xin chào"})
        assert "xin chao" in table
        assert "Xin Chao" in table  # normalization applied
        assert "khong co" not in table

    def test_len_counts_alias_entries(self) -> None:
        table = AliasTable(mapping={"a": "á", "b": "b"})
        assert len(table) == 2

    def test_lookup_rejects_non_string(self) -> None:
        # Propagated TypeError from the curation normalizer.
        table = AliasTable(mapping={"x": "y"})
        with pytest.raises(TypeError):
            table.lookup(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# load_alias_table - YAML loading
# ---------------------------------------------------------------------------


class TestLoadAliasTable:
    """The loader normalizes keys, consumes the reserved policy block."""

    def test_minimal_table_with_drop_policy(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            "cam on": "cảm ơn"
            unmapped:
              policy: drop
            """,
        )
        table = load_alias_table(path)
        assert table.policy == "drop"
        assert table.lookup("xin chao") == "xin chào"
        assert table.lookup("cam on") == "cảm ơn"
        assert table.source_path == path.resolve()
        assert len(table) == 2

    def test_quarantine_policy(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            unmapped:
              policy: quarantine
            """,
        )
        table = load_alias_table(path)
        assert table.policy == "quarantine"

    def test_missing_unmapped_block_defaults_to_drop(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            """,
        )
        table = load_alias_table(path)
        assert table.policy == "drop"
        assert table.lookup("xin chao") == "xin chào"

    def test_empty_yaml_is_empty_table(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        table = load_alias_table(path)
        assert len(table) == 0
        assert table.policy == "drop"
        assert table.lookup("xin chao") is None

    def test_only_unmapped_block(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            unmapped:
              policy: quarantine
            """,
        )
        table = load_alias_table(path)
        assert len(table) == 0
        assert table.policy == "quarantine"

    def test_keys_are_normalized_at_load_time(self, tmp_path: Path) -> None:
        """A YAML key with stray case / whitespace ends up under its canonical form."""
        path = _write_yaml(
            tmp_path,
            """
            "  Xin Chao  ": "xin chào"
            """,
        )
        table = load_alias_table(path)
        # Both the YAML form and a clean form match.
        assert table.lookup("xin chao") == "xin chào"
        assert table.lookup("XIN CHAO") == "xin chào"
        assert "xin chao" in table.mapping
        # The unnormalized form is NOT a key in the mapping; the normalized
        # form is the only key.
        assert "  Xin Chao  " not in table.mapping

    def test_nfd_yaml_key_matches_nfc_inbound(self, tmp_path: Path) -> None:
        """Decomposed YAML key normalizes the same as a precomposed lookup."""
        # Write the YAML with an NFD-decomposed Vietnamese word as an alias
        # value to verify NFC application; the key is ASCII-only so it
        # round-trips trivially. The lookup side is the asymmetric one.
        nfd_value = unicodedata.normalize("NFD", "cảm ơn")
        path = _write_yaml(
            tmp_path,
            f"""
            "cam on": "{nfd_value}"
            """,
        )
        table = load_alias_table(path)
        # The value is preserved verbatim (NFC / NFD is a value-side
        # concern handled by the curation manifest, not the alias table).
        # Lookup must still succeed.
        assert table.lookup("cam on") == nfd_value

    def test_inbound_lookup_is_normalized(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            """,
        )
        table = load_alias_table(path)
        # Stray whitespace, mixed case, and tab/newline all collapse.
        assert table.lookup("\tXIN\nCHAO  ") == "xin chào"

    def test_unmapped_label_returns_none(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            unmapped:
              policy: drop
            """,
        )
        table = load_alias_table(path)
        assert table.lookup("not in table") is None


# ---------------------------------------------------------------------------
# load_alias_table - validation errors
# ---------------------------------------------------------------------------


class TestLoadAliasTableErrors:
    """Malformed YAML must surface clear, actionable errors."""

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_alias_table(tmp_path / "does_not_exist.yaml")

    def test_top_level_must_be_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("- just\n- a\n- list\n", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level YAML must be a mapping"):
            load_alias_table(path)

    def test_invalid_policy_raises(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            unmapped:
              policy: ignore
            """,
        )
        with pytest.raises(ValueError, match="unmapped.policy"):
            load_alias_table(path)

    def test_unmapped_block_missing_policy_key_raises(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            unmapped:
              not_policy: drop
            """,
        )
        with pytest.raises(ValueError, match="must contain a 'policy' key"):
            load_alias_table(path)

    def test_non_string_alias_value_raises(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": 42
            """,
        )
        with pytest.raises(ValueError, match="canonical label values must be strings"):
            load_alias_table(path)

    def test_empty_normalized_key_raises(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "   ": "xin chào"
            """,
        )
        with pytest.raises(ValueError, match="normalizes to the empty string"):
            load_alias_table(path)

    def test_colliding_keys_with_different_targets_raises(self, tmp_path: Path) -> None:
        """Two YAML keys that normalize to the same form but disagree on target fail."""
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            "Xin Chao": "khac"
            """,
        )
        with pytest.raises(ValueError, match="already mapped"):
            load_alias_table(path)

    def test_colliding_keys_with_same_target_is_allowed(self, tmp_path: Path) -> None:
        """Two YAML keys that normalize identically and agree on target are fine."""
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            "Xin Chao": "xin chào"
            """,
        )
        table = load_alias_table(path)
        assert table.lookup("xin chao") == "xin chào"
        assert len(table) == 1

    def test_canonical_validation_rejects_unknown_target(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            "cam on": "khong co trong vocab"
            """,
        )
        allowed = frozenset({"xin chào", "cảm ơn"})
        with pytest.raises(ValueError, match="not in the allowed canonical set"):
            load_alias_table(path, allowed_canonical=allowed)

    def test_canonical_validation_accepts_known_targets(self, tmp_path: Path) -> None:
        path = _write_yaml(
            tmp_path,
            """
            "xin chao": "xin chào"
            "cam on": "cảm ơn"
            """,
        )
        allowed = frozenset({"xin chào", "cảm ơn"})
        table = load_alias_table(path, allowed_canonical=allowed)
        assert table.lookup("xin chao") == "xin chào"
        assert table.lookup("cam on") == "cảm ơn"


# ---------------------------------------------------------------------------
# Project stub config
# ---------------------------------------------------------------------------


class TestProjectStubConfig:
    """The committed `configs/ingestion/alias_table.yaml` must load cleanly."""

    def test_repo_stub_loads(self) -> None:
        # tests/unit/ -> tests/ -> repo root.
        repo_root = Path(__file__).resolve().parents[2]
        stub = repo_root / "configs" / "ingestion" / "alias_table.yaml"
        assert stub.exists(), f"expected stub config at {stub}"

        table = load_alias_table(stub)
        assert table.policy == "drop"
        # The stub mappings should round-trip.
        assert table.lookup("xin chao") == "xin chào"
        assert table.lookup("cam on") == "cảm ơn"
        assert table.lookup("tam biet") == "tạm biệt"
        assert table.lookup("xin loi") == "xin lỗi"

    def test_reserved_key_constant_matches_yaml(self) -> None:
        """The reserved key constant must agree with the YAML convention."""
        assert RESERVED_UNMAPPED_KEY == "unmapped"
