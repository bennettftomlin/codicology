"""Mathematics as the reader will see it: the recogniser's inline TeX set as
text (fractions, scripts, unit powers as characters or <sub>/<sup>), and
display equations as MathML through pandoc where it is installed.
"""
from __future__ import annotations

import html
import os
import re
from .tex import GREEK, MATH_SIGNS, _DISPLAY_MATH


# Fractions Unicode has as one character. Others are set as raised numerator,
# fraction slash, lowered denominator.
VULGAR = {"1/2": "½", "1/3": "⅓", "2/3": "⅔", "1/4": "¼", "3/4": "¾",
          "1/5": "⅕", "2/5": "⅖", "3/5": "⅗", "4/5": "⅘", "1/6": "⅙",
          "5/6": "⅚", "1/7": "⅐", "1/8": "⅛", "3/8": "⅜", "5/8": "⅝",
          "7/8": "⅞", "1/9": "⅑", "1/10": "⅒"}


_RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


_LOWERED = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


_FRACTION = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")


_MATH_FORMS = {"text", "mathrm", "mathit", "mathbf", "frac", "dfrac", "tfrac",
               "circ"}


def _set_fraction(m) -> str:
    over, under = m.group(1).strip(), m.group(2).strip()
    if re.fullmatch(r"[0-9]+", over) and re.fullmatch(r"[0-9]+", under):
        return (VULGAR.get(f"{over}/{under}")
                or over.translate(_RAISED) + "⁄" + under.translate(_LOWERED))

    def term(t):        # "100 cc./kg." over 10 is (100 cc./kg.)/10
        if not re.search(r"[\s+\-−×·/]", t):
            return t
        depth = 0           # already one bracketed group: leave it
        for k, ch in enumerate(t):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and k < len(t) - 1:
                return f"({t})"
        return t if t.startswith("(") else f"({t})"
    return f"{term(over)}/{term(under)}"


def _math_as_text(t: str) -> str:
    """Recogniser TeX as the letters and signs it stands for; other commands
    and braces are dropped."""
    def name(m):
        word = m.group(1)
        if word in _MATH_FORMS:
            return m.group(0)       # has arguments: set below
        return GREEK.get(word) or MATH_SIGNS.get(word) or word

    # Names first: \mu\text{g} unwrapped first would read \mug.
    t = re.sub(r"\\([A-Za-z]+)", name, t)
    t = re.sub(r"\\(?:text|mathrm|mathit|mathbf)\{([^}]*)\}", r"\1", t)
    while True:     # innermost first, so a fraction over a fraction sets
        t, n = _FRACTION.subn(_set_fraction, t)
        if not n:
            break
    t = re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ)", "°", t)
    t = t.replace("\\,", ",").replace("\\", "")
    return t


_SUPERSCRIPT = str.maketrans("0123456789+-−=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱ")


_SCRIPT = re.compile(r"([_^])\s*(?:\{([^{}]*)\}|([^\s{}_^]))")


def _scripts_as_html(t: str) -> str:
    """TeX's subscripts and powers, in what is otherwise text, as HTML."""
    def one(m):
        inner = m.group(2) if m.group(2) is not None else m.group(3)
        inner = inner.strip()
        if not inner:
            return ""
        if m.group(1) == "_":
            return f"<sub>{inner}</sub>"
        if all(ch in "0123456789+-−=()ni" for ch in inner):
            return inner.translate(_SUPERSCRIPT)
        return f'<sup class="power">{inner}</sup>'
    return _SCRIPT.sub(one, t)


def normalize_math(body: str, scripts: bool = False) -> str:
    """Inline <math> TeX (Greek, fractions, signs) set as plain text, since
    no EPUB reader renders LaTeX.

    With `scripts`, subscripts and powers too. A power becomes superscript
    characters where it can, else <sup class="power">: a bare <sup> holding
    a figure is what the note linkers take for a call.
    """
    def clean(m):
        t = _math_as_text(m.group(1))
        return _scripts_as_html(t) if scripts else t
    # Display math (display="block", set by the recogniser) is exempt: its
    # structure is all it has. The Equation label is not consulted; the
    # extra blocks it names are run-in expressions that read better as text.
    return re.sub(r"<math(?![^>]*display=\"block\")[^>]*>(.*?)</math>",
                  clean, body, flags=re.S)


# A raised 2 or 3 on a unit of length is a power, not a note call: set as the
# character so no linker binds it. "in" is a word and a raised 1 can be a
# note mark, so neither is taken.
_UNIT_POWER = re.compile(
    r"(?<![A-Za-z])(mm|cm|km|m|ft)<sup>\s*([23])\s*</sup>")


def set_unit_powers(body: str) -> str:
    return _UNIT_POWER.sub(
        lambda m: m.group(1) + ("²" if m.group(2) == "2" else "³"), body)


# Display equations: the recogniser's TeX in <math display="block"> has no
# namespace, so readers show raw TeX. pandoc turns it into MathML; what it
# cannot parse, or everything when pandoc is missing, is set as <mtext>.
# The plain text also goes in alttext. pandoc's TeX annotation is dropped:
# the build's word checks would count "frac" as a word.
#
# Must be the last change to a page's text, after decisions are applied:
# decisions files address the TeX token stream.
MATHML_NS = "http://www.w3.org/1998/Math/MathML"


PANDOC_ENV = "CODICOLOGY_PANDOC"


_SEPARATOR = "CODICOLOGYEQUATIONSEPARATOR"


# Homebrew's pandoc before PATH's: a Calibre-launched build sees only the
# Homebrew directories, a terminal may find an older one first, and the same
# book should get the same equations wherever it is built.
_PREFERRED_PANDOC = ("/opt/homebrew/bin/pandoc", "/usr/local/bin/pandoc")


def _pandoc() -> "str | None":
    import shutil
    said = os.environ.get(PANDOC_ENV)
    if said:
        return said if os.access(said, os.X_OK) else None
    for path in _PREFERRED_PANDOC:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return shutil.which("pandoc")


def _mathml_from_pandoc(texs: "list[str]") -> "list[str | None]":
    """Each TeX equation as the inside of a MathML <math> element, or None
    where pandoc is missing or could not parse it."""
    exe = _pandoc()
    if not exe or not texs:
        return [None] * len(texs)
    return _in_batches(exe, list(texs))


# Pandoc 3 reads TeX until braces balance, so an unclosed brace swallows the
# separator and the next equation. A batch that comes back short is halved,
# down to the single equation, so a bad one costs only itself.
def _in_batches(exe: str, texs: "list[str]") -> "list[str | None]":
    out = _one_pandoc(exe, texs)
    if out is not None:
        return out
    if len(texs) == 1:
        return [None]
    mid = len(texs) // 2
    return _in_batches(exe, texs[:mid]) + _in_batches(exe, texs[mid:])


def _one_pandoc(exe: str, texs: "list[str]") -> "list[str | None] | None":
    """The equations through one pandoc run, or None if it failed or a
    separator was swallowed."""
    import subprocess
    # Escape bare $ and %: to the recogniser they are money and percent, to
    # pandoc the end of the math and a TeX comment.
    doc = f"\n\n{_SEPARATOR}\n\n".join(
        "$$" + re.sub(r"(?<!\\)([$%])", r"\\\1",
                      re.sub(r"\s+", " ", t).strip())
        + "$$" for t in texs)
    try:
        done = subprocess.run([exe, "-f", "markdown", "-t", "html5",
                               "--mathml"], input=doc, capture_output=True,
                              text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    parts = re.split(rf"<p>\s*{_SEPARATOR}\s*</p>", done.stdout)
    if len(parts) != len(texs):
        return None                     # never pair one with another's
    out = []
    for part in parts:
        m = re.search(r"<math\b[^>]*>\s*<semantics>(.*?)"
                      r"<annotation\b.*?</annotation>\s*</semantics>\s*</math>",
                      part, re.S)
        out.append(m.group(1).strip() if m else None)
    return out


def write_display_math(bodies: list) -> dict:
    """Every display equation of the book as MathML (see MATHML_NS), in
    place. Returns how many were set by pandoc and how many as text."""

    found = [(i, m) for i, b in enumerate(bodies)
             for m in _DISPLAY_MATH.finditer(b)]
    if not found:
        return {"mathml": 0, "text": 0}
    texs = [html.unescape(m.group(1)) for _, m in found]
    made = _mathml_from_pandoc(texs)
    stats = {"mathml": 0, "text": 0}
    new = {}
    for (i, m), tex, inner in zip(found, texs, made):
        plain = re.sub(r"\s+", " ", _math_as_text(tex)).strip()
        if inner is None:
            inner = f"<mtext>{html.escape(plain, quote=False)}</mtext>"
            stats["text"] += 1
        else:
            stats["mathml"] += 1
        new.setdefault(i, []).append((m.start(), m.end(), (
            f'<math xmlns="{MATHML_NS}" display="block" '
            f'alttext="{html.escape(plain)}">{inner}</math>')))
    for i, edits in new.items():
        b = bodies[i]
        for lo, hi, text in sorted(edits, reverse=True):
            b = b[:lo] + text + b[hi:]
        bodies[i] = b
    return stats
