"""Vietnamese label normalization for the curation pipeline.

This module implements the canonical label-normalization contract used by the
`Curation Pipeline` (design Component 1) and reused by the external-ingestion
alias-table matcher (design Component 2). The contract, in order, is:

1. **Unicode NFC**: collapse decomposed sequences to their precomposed form so
   that visually identical labels compare equal as strings.
2. **`strip()`**: remove leading and trailing whitespace.
3. **Internal whitespace collapse**: replace any run of Unicode whitespace
   inside the string with a single ASCII space.
4. **ASCII-only lowercase**: lowercase only the ASCII letters ``A``-``Z`` to
   ``a``-``z``. Vietnamese diacritic characters (e.g. ``Á``, ``Ế``, ``Ơ``,
   ``Ấ``) are left untouched so that the canonical strings frozen in the
   manifest exactly match what appears in ``Dataset/label.xlsx``.
5. **Punctuation is preserved**, but a ``has_special_chars`` flag is raised
   whenever the label contains any of ``?``, ``/``, ``(``, ``)`` so that the
   alias-table author can audit the (~32) such labels.

The normalizer is **idempotent** by construction: each step is itself
idempotent on its own output, and the steps are ordered such that no later
step can re-introduce input that an earlier step would have changed. This is
the property exercised by Property 3 in the design's correctness-properties
section.

Validates: Requirements 1.1, 2.2.
Design: Component 1 Curation Pipeline - Vietnamese label normalization edge
cases.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = [
    "SPECIAL_CHARS",
    "NormalizationResult",
    "has_special_chars",
    "normalize_label",
    "normalize",
]


#: Characters whose presence triggers ``has_special_chars=True``. These match
#: the punctuation observed in ``Dataset/label.xlsx`` for labels that need a
#: human review (questions, slash-separated alternatives, parenthetical
#: clarifications). The set is frozen at module load time.
SPECIAL_CHARS: frozenset[str] = frozenset({"?", "/", "(", ")"})


# Pre-compiled regex for collapsing any run of Unicode whitespace into a
# single ASCII space. ``\s`` in Python's regex engine matches Unicode
# whitespace by default, which is what we want: tabs, non-breaking spaces,
# and assorted exotic separators all collapse to one ``" "``.
_WHITESPACE_RUN = re.compile(r"\s+")


def _ascii_lowercase(s: str) -> str:
    """Lowercase only ASCII ``A``-``Z`` to ``a``-``z``.

    Unlike :py:meth:`str.lower`, this does **not** touch any non-ASCII
    character. Vietnamese precomposed uppercase letters such as ``Á`` (U+00C1)
    or ``Ế`` (U+1EBE) survive unchanged. The implementation walks the string
    once and offsets each ASCII upper byte by 32, which is the same operation
    Python performs in the C-level fast path for pure-ASCII strings.
    """
    # ``str.translate`` with a precomputed table is materially faster than a
    # generator expression for the typical label length (1-30 chars), and it
    # has the same semantics for non-ASCII code points (they are not in the
    # table, so they pass through untouched).
    return s.translate(_ASCII_LOWER_TABLE)


# Build the translation table once at import time. Each upper-ASCII code
# point maps to its lower-ASCII counterpart; everything else is absent from
# the table and therefore passed through unchanged.
_ASCII_LOWER_TABLE: dict[int, int] = {
    ord(ch): ord(ch.lower()) for ch in (chr(c) for c in range(ord("A"), ord("Z") + 1))
}


def has_special_chars(s: str) -> bool:
    """Return ``True`` iff ``s`` contains any of ``?``, ``/``, ``(``, ``)``.

    The check operates on the raw input string. Callers that want the flag to
    reflect the canonical form should pass ``normalize_label(s)`` instead;
    however, normalization preserves ``SPECIAL_CHARS`` exactly, so the result
    is the same in practice.
    """
    return any(ch in SPECIAL_CHARS for ch in s)


def normalize_label(s: str) -> str:
    """Return the canonical Vietnamese label string for ``s``.

    See the module docstring for the four-step contract. The function is
    pure and idempotent: ``normalize_label(normalize_label(s)) ==
    normalize_label(s)`` for every ``str`` input.

    Raises
    ------
    TypeError
        If ``s`` is not a ``str``. ``pandas`` may surface ``float('nan')``
        for blank cells, so callers are expected to coerce missing values
        upstream rather than relying on this function to silently absorb
        them.
    """
    if not isinstance(s, str):
        raise TypeError(
            f"normalize_label expected str, got {type(s).__name__}; "
            "coerce missing values upstream of the curation pipeline"
        )

    # 1. NFC: precompose any decomposed diacritic sequences.
    s = unicodedata.normalize("NFC", s)
    # 2. Trim leading and trailing whitespace.
    s = s.strip()
    # 3. Collapse any run of Unicode whitespace into a single ASCII space.
    s = _WHITESPACE_RUN.sub(" ", s)
    # 4. Lowercase only ASCII letters; leave diacritics untouched.
    s = _ascii_lowercase(s)
    return s


# Backwards-friendly short alias used inside the curation package. Public
# callers should prefer :func:`normalize_label` for clarity.
normalize = normalize_label


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Both halves of normalization in a single immutable record.

    Attributes
    ----------
    normalized:
        The canonical form returned by :func:`normalize_label`.
    has_special_chars:
        ``True`` iff the normalized form contains any character in
        :data:`SPECIAL_CHARS`. The flag is computed on the canonical form so
        that a downstream consumer can audit ``label_normalized`` directly.
    """

    normalized: str
    has_special_chars: bool

    @classmethod
    def from_raw(cls, s: str) -> "NormalizationResult":
        """Build a :class:`NormalizationResult` from a raw label string.

        The flag is computed against the normalized form because special
        characters in :data:`SPECIAL_CHARS` are all ASCII and therefore
        survive the four normalization steps unchanged. Computing on the
        canonical form keeps the audit invariant
        (``flag(s) == flag(normalize_label(s))``) trivially true.
        """
        norm = normalize_label(s)
        return cls(normalized=norm, has_special_chars=has_special_chars(norm))
