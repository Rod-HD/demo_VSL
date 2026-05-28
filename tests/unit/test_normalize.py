"""Unit tests for ``vsl.curation.normalize``.

Covers tasks.md task 2.1 (Phase 1 - Curation Pipeline):

* NFC normalization collapses decomposed diacritic sequences.
* ``strip()`` removes leading and trailing whitespace.
* Internal whitespace runs collapse to a single ASCII space.
* Only ASCII ``A``-``Z`` are lowercased; Vietnamese precomposed uppercase
  diacritics are preserved exactly.
* ``has_special_chars`` flags ``?``, ``/``, ``(``, ``)``.
* The normalizer is idempotent.

Validates: Requirements 1.1, 2.2.
Design: Component 1 Curation Pipeline - Vietnamese label normalization edge
cases.
"""

from __future__ import annotations

import unicodedata

import pytest

from vsl.curation.normalize import (
    SPECIAL_CHARS,
    NormalizationResult,
    has_special_chars,
    normalize_label,
)


# ---------------------------------------------------------------------------
# normalize_label - core contract
# ---------------------------------------------------------------------------


class TestNormalizeLabel:
    """The four-step normalization contract from design Component 1."""

    def test_ascii_lowercase_simple(self) -> None:
        """ASCII uppercase letters fold to lowercase."""
        assert normalize_label("HELLO") == "hello"

    def test_ascii_letters_in_mixed_string_are_lowercased(self) -> None:
        assert normalize_label("Xin Chao") == "xin chao"

    def test_strip_leading_and_trailing_whitespace(self) -> None:
        assert normalize_label("   xin chào   ") == "xin chào"

    def test_strip_handles_tabs_and_newlines(self) -> None:
        assert normalize_label("\t\n  cảm ơn \r\n") == "cảm ơn"

    def test_internal_whitespace_collapses_to_single_space(self) -> None:
        assert normalize_label("xin     chào") == "xin chào"

    def test_internal_mixed_whitespace_collapses(self) -> None:
        # Tab + multiple spaces + newline between words should become one space.
        assert normalize_label("xin\t  \nchào") == "xin chào"

    def test_vietnamese_diacritics_are_preserved(self) -> None:
        """Precomposed Vietnamese letters survive unchanged."""
        assert normalize_label("cảm ơn") == "cảm ơn"
        assert normalize_label("tạm biệt") == "tạm biệt"
        assert normalize_label("xin lỗi") == "xin lỗi"

    def test_vietnamese_uppercase_diacritics_are_not_lowercased(self) -> None:
        """ASCII-only lowercasing leaves precomposed uppercase diacritics alone.

        This is the design contract: "lowercase ASCII letters (preserve
        diacritics)". A naive ``str.lower()`` would lowercase ``Á`` to ``á``;
        the curation contract pins the canonical form to whatever appears in
        the spreadsheet so the manifest stays byte-identical.
        """
        # ASCII letters lowercase, the precomposed uppercase ``Á`` (U+00C1)
        # and ``Ế`` (U+1EBE) are left as-is.
        assert normalize_label("ÁBC ẾF") == "Ábc Ếf"

    def test_nfc_collapses_decomposed_sequences(self) -> None:
        """NFD input must produce the same canonical form as NFC input."""
        nfd = unicodedata.normalize("NFD", "cảm ơn")
        nfc = unicodedata.normalize("NFC", "cảm ơn")
        assert nfd != nfc  # sanity: the two encodings differ as raw bytes
        assert normalize_label(nfd) == normalize_label(nfc) == "cảm ơn"

    def test_output_is_in_nfc_form(self) -> None:
        result = normalize_label(unicodedata.normalize("NFD", "Ế"))
        assert unicodedata.is_normalized("NFC", result)

    def test_empty_string_is_unchanged(self) -> None:
        assert normalize_label("") == ""

    def test_whitespace_only_string_becomes_empty(self) -> None:
        assert normalize_label("   \t\n  ") == ""

    def test_punctuation_is_preserved_in_output(self) -> None:
        assert normalize_label("ai (có)?") == "ai (có)?"
        assert normalize_label("này/kia") == "này/kia"

    def test_non_string_input_raises_type_error(self) -> None:
        # ``pandas`` surfaces ``float('nan')`` for blank cells; the contract
        # is that callers must coerce upstream rather than relying on the
        # normalizer to absorb that quietly.
        with pytest.raises(TypeError):
            normalize_label(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            normalize_label(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Idempotence
# ---------------------------------------------------------------------------


class TestIdempotence:
    """Property 3 (curtailed example form): ``normalize(normalize(s)) == normalize(s)``."""

    @pytest.mark.parametrize(
        "raw",
        [
            "  xin chào  ",
            "Xin\tChào",
            "cảm    ơn",
            "ÁBC ẾF",
            "ai (có)?",
            "này/kia",
            "",
            "   ",
            unicodedata.normalize("NFD", "cảm ơn"),
            "MIXED Áa  bcd\tế",
        ],
    )
    def test_double_application_is_a_fixed_point(self, raw: str) -> None:
        once = normalize_label(raw)
        twice = normalize_label(once)
        assert once == twice


# ---------------------------------------------------------------------------
# has_special_chars
# ---------------------------------------------------------------------------


class TestHasSpecialChars:
    """``?``, ``/``, ``(``, ``)`` must light up the audit flag."""

    @pytest.mark.parametrize("ch", sorted(SPECIAL_CHARS))
    def test_each_special_char_is_flagged(self, ch: str) -> None:
        assert has_special_chars(f"label{ch}suffix") is True

    @pytest.mark.parametrize(
        "label",
        [
            "xin chào",
            "cảm ơn",
            "tạm biệt",
            "",
            "ABC",
            "no-punct.here",
            "comma, ok",
        ],
    )
    def test_clean_labels_are_not_flagged(self, label: str) -> None:
        assert has_special_chars(label) is False

    def test_multiple_special_chars_in_one_label(self) -> None:
        assert has_special_chars("ai (có)?") is True

    def test_special_chars_are_preserved_through_normalization(self) -> None:
        """Normalization must not change ``has_special_chars``."""
        for raw in [
            "  Có (gì)?  ",
            "này/kia",
            "(thử)",
            "what?",
        ]:
            assert has_special_chars(raw) == has_special_chars(normalize_label(raw))


# ---------------------------------------------------------------------------
# NormalizationResult
# ---------------------------------------------------------------------------


class TestNormalizationResult:
    """The dataclass packages both halves of normalization."""

    def test_from_raw_clean_label(self) -> None:
        r = NormalizationResult.from_raw("  Xin Chào  ")
        assert r.normalized == "xin chào"
        assert r.has_special_chars is False

    def test_from_raw_special_label(self) -> None:
        r = NormalizationResult.from_raw("Có (gì)?")
        assert r.normalized == "có (gì)?"
        assert r.has_special_chars is True

    def test_result_is_immutable(self) -> None:
        r = NormalizationResult.from_raw("xin chào")
        with pytest.raises((AttributeError, TypeError)):
            r.normalized = "other"  # type: ignore[misc]
