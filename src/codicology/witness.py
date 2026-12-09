"""The witness: tesseract, a classical reader that cannot invent, so its
silence is evidence of invention. Every caller reaches it here, so a test
can stand in for tesseract in one place.
"""
from __future__ import annotations

import functools
import re


def witness_available() -> bool:
    """Whether the classical reader this pipeline testifies with is installed."""
    import shutil
    return shutil.which("tesseract") is not None


@functools.lru_cache(maxsize=None)
def _classical_text(page_path: str) -> "str | None":
    """What the classical reader makes of the page, or None if unavailable."""
    import shutil
    import subprocess
    if not shutil.which("tesseract"):
        return None
    try:
        return subprocess.run(["tesseract", page_path, "stdout", "--psm", "3"],
                              capture_output=True, text=True,
                              timeout=300).stdout
    except Exception:
        return None


@functools.lru_cache(maxsize=None)
def _classical_word_count(page_path: str, min_len: int = 2) -> "int | None":
    """How many words tesseract finds on the page, or None if unavailable.
    It also goes silent on some real pages, so silence may raise suspicion
    but never convict on its own."""
    import shutil
    import subprocess
    if not shutil.which("tesseract"):
        return None
    try:
        r = subprocess.run(["tesseract", page_path, "stdout", "--psm", "3"],
                           capture_output=True, text=True, timeout=120)
        return len(re.findall(r"[A-Za-z]{%d,}" % min_len, r.stdout))
    except Exception:
        return None
