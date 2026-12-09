"""Small helpers for page markup and text: tag stripping, note-call figures,
character settings, Roman numerals. Imports nothing else from codicology.
"""
from __future__ import annotations

import html
import re


def _strip_tags(fragment: str) -> str:
    """The words of a fragment, with markup removed.

    Block tags leave a space (adjacent blocks must not run words together);
    inline tags leave nothing. Only tag-shaped text is removed, so a bare
    "<" in the text survives.
    """
    spaced = re.sub(r"</(?:p|div|h[1-6]|li|tr|td|th|table|section|figure|"
                    r"figcaption|blockquote|ol|ul|br)\s*>|<(?:br|hr)\s*/?>",
                    " ", fragment, flags=re.I)
    return html.unescape(_TAG.sub("", spaced)).strip()


# A tag: a name, then attributes that each carry a value ("<b and c>" is
# text). Comments, declarations and processing instructions also match.
_TAG = re.compile(
    r"<!--.*?-->|<[!?][A-Za-z][^<>]*>"
    r"|</?[A-Za-z][\w:.-]*"
    r"(?:\s+[\w:.-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'<>]+))*\s*/?>",
    re.S)


RUNNING_HEAD_MAX_CHARS = 60


BODY_MARKER = re.compile(r"<sup>\s*(\d{1,3})\s*</sup>")


def _roman_to_int(s: str) -> "int | None":
    """The value of a Roman numeral, or None if it is not one.

    Strict: it must re-render exactly, so "IIII" and "VX" are refused.
    """
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = prev = 0
    for ch in reversed(s.upper()):
        if ch not in values:
            return None
        v = values[ch]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    if not 1 <= total <= 99:
        return None
    tens = ["", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC"]
    ones = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]
    return total if tens[total // 10] + ones[total % 10] == s.upper() else None


# Character variants that do not change which word it is (curly quotes,
# dashes, ligatures, ellipsis).
_SETTING = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": "''",
    "–": "-", "—": "-", "‒": "-", "−": "-", "…": "...",
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    "ﬅ": "st", "ﬆ": "st",
})
