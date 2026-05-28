"""Property-based tests for ``vsl.curation.normalize``.

Implements **Property 3** from design.md / Correctness Properties:

    For any Vietnamese label string ``s``,
        normalize(normalize(s)) == normalize(s)            (idempotence)
        normalize(s) is in Unicode NFC form
        ASCII letters are lowercased
        if s (after NFC) is a key in the configured alias table, then
        normalize(s) equals the alias-table value (within the same idempotent
        normalization).

The alias-table portion of Property 3 is forward-looking: the loader at
``configs/ingestion/alias_table.yaml`` and ``vsl.ingestion.alias_table`` are
introduced in tasks 3.2 and 3.8. The properties exercised here cover the
``normalize_label`` contract only; the alias-table application property will
be added as part of task 3.8 once the loader exists.

Validates: Requirement 2.2.
Design: Correctness Properties - Property 3.
"""

from __future__ import annotations

import unicodedata

from hypothesis import given, settings
from hypothesis import strategies as st

from vsl.curation.normalize import normalize_label


# ---------------------------------------------------------------------------
# Strategy: Vietnamese-style strings
# ---------------------------------------------------------------------------

# Precomposed Vietnamese diacritic letters (lowercase). NFC keeps every one of
# these as a single codepoint, so they are stable under the normalize contract
# (no decomposition, not ASCII A-Z, not whitespace).
_VIETNAMESE_LOWER = (
    # a family
    "áàảãạăằắẳẵặâầấẩẫậ"
    # e family
    "éèẻẽẹêềếểễệ"
    # i family
    "íìỉĩị"
    # o family
    "óòỏõọôồốổỗộơờớởỡợ"
    # u family
    "úùủũụưừứửữự"
    # y family
    "ýỳỷỹỵ"
    # đ
    "đ"
)
# The matching uppercase precomposed forms (also single NFC codepoints).
_VIETNAMESE_UPPER = _VIETNAMESE_LOWER.upper()

_ASCII_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_DIGITS = "0123456789"
_WHITESPACE = " \t\n\r\u00a0"  # space, tab, newline, CR, NBSP
_SPECIALS = "?/()-,."

# The full alphabet shown to Hypothesis. Mixing every category in one call to
# ``st.text`` is materially better than ``one_of(...)`` over per-category
# strategies because it lets Hypothesis interleave categories within one
# example, which is exactly the input shape the normalizer has to handle.
_ALPHABET = (
    _ASCII_LETTERS
    + _DIGITS
    + _VIETNAMESE_LOWER
    + _VIETNAMESE_UPPER
    + _WHITESPACE
    + _SPECIALS
)


def _vietnamese_text() -> st.SearchStrategy[str]:
    """Hypothesis strategy: Vietnamese-style label-like strings.

    The alphabet covers ASCII letters and digits, precomposed Vietnamese
    diacritic letters (both cases), whitespace runs (space, tab, newline,
    NBSP), and the punctuation observed in ``Dataset/label.xlsx`` audit
    flags (``?``, ``/``, parentheses, comma, period, hyphen). Length is
    capped at 50 characters so each generated example stays well within
    the size of any real label.
    """
    return st.text(alphabet=_ALPHABET, min_size=0, max_size=50)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


@settings(deadline=None, max_examples=200)
@given(s=_vietnamese_text())
def test_normalize_is_idempotent(s: str) -> None:
    """``normalize(normalize(s)) == normalize(s)`` for every input.

    This is the core idempotence half of Property 3. It must hold for every
    string the user can produce, including empty strings and whitespace-only
    strings (which collapse to ``""``).
    """
    once = normalize_label(s)
    twice = normalize_label(once)
    assert once == twice


@settings(deadline=None, max_examples=200)
@given(s=_vietnamese_text())
def test_normalize_output_is_in_nfc_form(s: str) -> None:
    """The output of ``normalize_label`` is in Unicode NFC form.

    NFC is the canonical composition form: every decomposable sequence is
    collapsed to its precomposed equivalent. ``unicodedata.is_normalized``
    is the spec-compliant check; ``normalize("NFC", x) == x`` is also true
    by definition for any NFC string.
    """
    out = normalize_label(s)
    assert unicodedata.is_normalized("NFC", out)
    assert unicodedata.normalize("NFC", out) == out


@settings(deadline=None, max_examples=200)
@given(s=_vietnamese_text())
def test_normalize_strips_leading_and_trailing_whitespace(s: str) -> None:
    """The output has no leading or trailing whitespace.

    ``normalize_label`` calls ``.strip()`` after NFC, so the output is its
    own ``strip()`` fixed point.
    """
    out = normalize_label(s)
    assert out == out.strip()


@settings(deadline=None, max_examples=200)
@given(s=_vietnamese_text())
def test_normalize_collapses_internal_whitespace(s: str) -> None:
    """The output never contains two consecutive ASCII spaces.

    Internal runs of Unicode whitespace are collapsed to a single ASCII
    space; combined with the surrounding ``strip()``, this rules out any
    ``"  "`` substring anywhere in the result.
    """
    out = normalize_label(s)
    assert "  " not in out


@settings(deadline=None, max_examples=200)
@given(s=_vietnamese_text())
def test_normalize_lowercases_ascii_letters(s: str) -> None:
    """No ASCII ``A``-``Z`` survives in the output.

    The contract is "lowercase only ASCII letters"; we check that no ASCII
    uppercase character is present anywhere in the canonical form. Non-ASCII
    uppercase precomposed letters like ``Á`` are explicitly *not* covered by
    this property — they are handled by the diacritic-preservation property
    below.
    """
    out = normalize_label(s)
    for ch in out:
        if ch.isascii() and ch.isalpha():
            assert ch.islower(), (
                f"ASCII uppercase {ch!r} survived in normalize_label({s!r}) -> {out!r}"
            )


@settings(deadline=None, max_examples=200)
@given(s=_vietnamese_text())
def test_normalize_preserves_precomposed_diacritics(s: str) -> None:
    """Every lowercase precomposed Vietnamese letter in NFC(``s``) survives.

    The four normalization steps are: NFC, strip, collapse-internal-whitespace,
    ASCII-only-lowercase. None of those removes a non-whitespace, non-ASCII
    character. Therefore the count of any lowercase precomposed Vietnamese
    letter (``á``, ``ế``, ``ơ``, ``ử``, ``ợ``, ...) in ``normalize_label(s)``
    must equal its count in NFC(s).

    Uppercase precomposed Vietnamese letters are also preserved by the
    contract ("lowercase only ASCII letters"), but they appear in NFC(s)
    rather than s, so we count them in NFC(s) for the assertion to hold
    independently of the input form.
    """
    nfc = unicodedata.normalize("NFC", s)
    out = normalize_label(s)

    # Lowercase precomposed letters: count must match exactly.
    for ch in _VIETNAMESE_LOWER:
        assert out.count(ch) == nfc.count(ch), (
            f"diacritic {ch!r} count drifted: "
            f"input NFC count={nfc.count(ch)}, output count={out.count(ch)}, "
            f"input={s!r}, output={out!r}"
        )

    # Uppercase precomposed letters survive too, because the lowercaser only
    # touches ASCII A-Z. The property is the same equality as above.
    for ch in _VIETNAMESE_UPPER:
        assert out.count(ch) == nfc.count(ch), (
            f"uppercase diacritic {ch!r} count drifted: "
            f"input NFC count={nfc.count(ch)}, output count={out.count(ch)}, "
            f"input={s!r}, output={out!r}"
        )
