"""Printed page numbers: read from running heads and feet, checked against
reading order, gaps filled where the arithmetic closes.
"""
from __future__ import annotations

import re
from PIL import Image
from typing import TYPE_CHECKING, NamedTuple
from . import progress
from .backends import FURNITURE_LABELS
from .markup import BODY_MARKER, RUNNING_HEAD_MAX_CHARS, _roman_to_int, _strip_tags

if TYPE_CHECKING:
    from .backends import OCRBackend


class Folio(NamedTuple):
    """The printed page number read off one page, and how much to trust it."""
    index: int
    number: int | None
    text: str            # the running head as recognised, for a human to check
    confident: bool


# Folios are integers that sort in book order: Roman i…xcix is carried as
# i - 1000, Arabic as itself, chapter-page "4-9" as 4009, appendix "B-14" as
# 101014.
ROMAN_FOLIO_BASE = 1000


_ROMAN_TENS = ["", "x", "xx", "xxx", "xl", "l", "lx", "lxx", "lxxx", "xc"]


_ROMAN_ONES = ["", "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix"]


def folio_label(n: int) -> str:
    """A folio as the page prints it, from the integer it is carried as.

    Roman comes back lowercase.
    """
    if n < 0:                                  # front matter, Roman
        k = n + ROMAN_FOLIO_BASE
        return _ROMAN_TENS[k // 10] + _ROMAN_ONES[k % 10] if 1 <= k <= 99 else str(n)
    if n >= 100 * 1000:                        # appendix, "B-14"
        return f"{chr(ord('A') + n // 1000 - 100)}-{n % 1000}"
    if n >= 1000:                              # chapter-page, "4-9"
        return f"{n // 1000}-{n % 1000}"
    return str(n)


def parse_folio(text: str) -> int | None:
    """
    The page number out of a running head, or None if the line is not one.

    Read at either end of a short line that also carries letters. A bare
    number is rejected: it may be a stray numeral from the body.
    """
    line = " ".join(text.split())
    if not line or len(line) > RUNNING_HEAD_MAX_CHARS:
        return None
    # Three digits at most, so a year in a head is never a folio.
    # "Page 303 of 496" goes first: the line often ends with a percentage
    # that the generic patterns would take as the number.
    pm = re.search(r"\bPage (\d{1,3}) of \d{1,4}\b", line)
    if pm:
        return int(pm.group(1))
    cm = (re.match(r"^(\d{1,2})-(\d{1,3})(?:\s|$)", line)
          or re.search(r"\s(\d{1,2})-(\d{1,3})$", line))
    # A chapter-page compound needs two letters on the line, or to be the
    # whole line. A zero-padded page ("3-06") is a manual's designation.
    if cm and (re.search(r"[A-Za-z]{2}", line) or line == cm.group(0).strip()):
        if not cm.group(2).startswith("0"):
            ch, pg = int(cm.group(1)), int(cm.group(2))
            if 1 <= ch <= 99 and 1 <= pg <= 999:
                return ch * 1000 + pg
    # Appendix pages ("B-14"), encoded past every numeric chapter.
    am = re.fullmatch(r"([A-Z])-([1-9]\d{0,2})", line.strip())
    if am:
        return (100 + ord(am.group(1)) - ord("A")) * 1000 + int(am.group(2))
    if not re.search(r"[A-Za-z]{3}", line):
        return None
    m = (re.match(r"^(\d{1,3})(?:\s*[•·|:\-]|\s)\s*\S", line)
         or re.search(r"(?:[•·|:\-]\s*|\s)(\d{1,3})$", line))
    if not m:
        return None
    n = int(m.group(1))
    return n if 1 <= n <= 999 else None


def folios_from_furniture(page_furniture: list[list[str]]) -> list[Folio]:
    """Folio records straight from already-recognised running heads and feet."""
    out: list[Folio] = []
    for i, texts in enumerate(page_furniture):
        number, shown = None, ""
        # Rank candidates rather than take the first that parses: a head like
        # "48 Hours" parses too. A line that is only a numeral outranks it.
        best_rank = 99
        for t in texts:
            t = " ".join(t.split())
            if t and not shown:
                shown = t
            n = parse_folio(t)
            rank = 1 if n is not None else 99
            # Strip decoration ("(56)", "((54"); the line is already known
            # to be furniture.
            bare = re.sub(r"^[^0-9A-Za-z]+|[^0-9A-Za-z]+$", "", t)
            if re.fullmatch(r"[1-9]\d?-[1-9]\d{0,2}", bare):
                ch, pg = bare.split("-")
                n, rank = int(ch) * 1000 + int(pg), 0
            elif re.fullmatch(r"[A-Z]-[1-9]\d{0,2}", bare):
                ch, pg = bare.split("-")
                n, rank = (100 + ord(ch) - ord("A")) * 1000 + int(pg), 0
            elif re.fullmatch(r"[1-9]\d{0,2}", bare):
                n, rank = int(bare), 0
            if n is None and re.fullmatch(r"[1-9]\d{0,2}", t):
                # A bare numeral is trusted here because the line is furniture.
                n, rank = int(t), 0
            if n is None and _roman_to_int(bare) is not None:
                # Roman front matter, as the whole line. _roman_to_int is
                # strict, and fill_folio_gaps drops one out of order.
                n, rank = _roman_to_int(bare) - ROMAN_FOLIO_BASE, 0
            if n is not None and rank < best_rank:
                number, shown, best_rank = n, t, rank
                if rank == 0:
                    break            # a naked folio needs no second opinion
        out.append(Folio(i, number, shown, number is not None))
    # A folio ascends; a value seen this often is the book's designation
    # ("FM 5-103"), not a page number.
    from collections import Counter
    freq = Counter(f.number for f in out if f.number is not None)
    constant = {n for n, c in freq.items() if c > 5}
    if constant:
        out = [f if f.number not in constant else
               Folio(f.index, f.number, f.text, False) for f in out]
    return out


# A page's own number fused into its last line ("bag-89"): taken only as a
# whole figure ending the page, after a letter, hyphen or comma and space,
# and not after a word that names what the number counts.
_TAKES_A_NUMBER = re.compile(
    r"(?:pages?|pp?|chapters?|ch|chap|tables?|figures?|figs?|sections?|sec|"
    r"vols?|volumes?|nos?|numbers?|parts?|lines?|notes?|items?|"
    r"paragraphs?|paras?)\.?$", re.I)


def strip_fused_folios(bodies: list[str], numbers: dict) -> list:
    """Take a page's own printed number off the end of its last line;
    return (page, number) for each."""
    removed = []
    for i, number in numbers.items():
        if not isinstance(number, int) or number <= 0 or i >= len(bodies):
            continue
        m = re.search(r"(?:(?<=[A-Za-z\-–])|(?<=[A-Za-z,(]\s)|(?<=[A-Za-z]\s\s))"
                      r"(\s*)%d(\s*(?:</[^>]+>\s*)*)$" % number, bodies[i])
        if not m:
            continue
        kept = bodies[i][:m.start(1)].rstrip()
        said = _strip_tags(kept).split()
        if not said or _TAKES_A_NUMBER.match(said[-1].strip("([\"“‘'")):
            continue
        bodies[i] = kept + m.group(2)
        removed.append((i, number))
    return removed


def strip_folio_superscripts(bodies: list[str],
                             folios: "list[Folio] | None") -> int:
    """Remove a page's own folio mistaken for a note marker.

    Only the page's last superscript, with nothing but markup after it, and
    equal to the page's folio. A phantom marker hides chapter boundaries
    from the note linker.
    """
    if not folios:
        return 0
    n = 0
    for f in folios:
        if f is None or f.number is None or not 0 <= f.index < len(bodies):
            continue
        b = bodies[f.index]
        marks = list(BODY_MARKER.finditer(b))
        if not marks:
            continue
        m = marks[-1]
        if int(m.group(1)) != f.number:
            continue
        if _strip_tags(b[m.end():]).strip():
            continue                      # prose follows: a real marker
        # The real marker is often left as digits glued to the preceding
        # word ("locations.1"); restore it. The group-alignment check
        # downstream refuses a wrong pairing.
        head, rest = b[:m.start()], b[m.end():]
        dm = re.search(r"(?<=[^\s\d>])(\d{1,3})\Z", head)
        if dm:
            head = head[:dm.start(1)] + f"<sup>{dm.group(1)}</sup>"
        bodies[f.index] = head + rest
        n += 1
    return n


def read_folios(page_paths: list[str], backend: "OCRBackend",
                locate_width: int = 1100, batch: int = 8) -> list[Folio]:
    """
    Read each page's printed number from its running head or foot.

    One downscaled full-page pass per page: the head's strip alone reads
    badly with no page to orient by. Misreads are caught by audit_folios.
    """
    pages: list[Image.Image | None] = []
    for path in page_paths:
        try:
            with Image.open(path) as im:
                page = im.convert("RGB").copy()
        except OSError:
            pages.append(None)
            continue
        if page.width > locate_width:
            f = locate_width / page.width
            page = page.resize((locate_width, max(8, int(page.height * f))),
                               Image.LANCZOS)
        pages.append(page)

    out: list[Folio] = []
    live = [(i, p) for i, p in enumerate(pages) if p is not None]
    results: dict[int, Folio] = {}
    for c0 in range(0, len(live), batch):
        chunk = live[c0:c0 + batch]
        try:
            preds = list(backend._predict([p for _, p in chunk]))
        except Exception:
            preds = [None] * len(chunk)
        for (i, _), pred in zip(chunk, preds):
            texts = [_strip_tags(getattr(b, "html", "") or "").strip()
                     for b in (getattr(pred, "blocks", None) or [])
                     if getattr(b, "label", "") in FURNITURE_LABELS]
            f = folios_from_furniture([texts])[0]
            results[i] = Folio(i, f.number, f.text, f.confident)
        done = min(c0 + batch, len(live))
        print(f"    read {done}/{len(live)} pages…")
        progress.emit(event="progress", phase="folios",
                      done=done, total=len(live))
    for i in range(len(page_paths)):
        out.append(results.get(i, Folio(i, None, "", False)))
    return out


class FolioAudit(NamedTuple):
    """What the printed numbers say about the order of the book."""
    read: int
    total: int
    inversions: list[tuple[int, int]]          # (page index, page index) out of order
    gaps: list[tuple[int, list[int]]]          # (page index after which, numbers absent)
    duplicates: list[tuple[int, list[int]]]    # (folio number, page indices)
    misreads: list[tuple[int, int]]            # (page index, number read but disbelieved)


def audit_folios(folios: list[Folio]) -> FolioAudit:
    """
    Compare the printed numbers against the order the pages are actually in.

    Only confident readings take part; pages with none are stepped over. A
    gap is reported only where fewer pages lie between two folios than
    numbers are missing.
    """
    good = [f for f in folios if f.confident and f.number is not None]

    # When compound folios carry the book, a bare number in the furniture is
    # a chapter number, and would fake an inversion at every chapter break.
    compound = sum(1 for f in good if f.number >= 1000)
    if compound > len(good) // 2:
        good = [f for f in good if f.number >= 1000]

    # A reading that fits neither neighbour, while they fit each other, is a
    # misread (e.g. "444" read as "44"), not an ordering fault.
    misreads: list[tuple[int, int]] = []
    kept: list[Folio] = []
    for k, f in enumerate(good):
        # The previous neighbour is the last reading kept: a discarded
        # misread must not vouch for the next one.
        prev = kept[-1] if kept else None
        nxt = good[k + 1] if k + 1 < len(good) else None
        if prev is not None and nxt is not None:
            span = nxt.index - prev.index
            neighbours_fit = 0 < nxt.number - prev.number <= span * 2 + 2
            fits_between = prev.number < f.number < nxt.number
            # A transposition is not a misread: it is left for the
            # inversion report.
            swap_left = prev.number > f.number and f.number > (
                good[k - 2].number if k >= 2 else f.number - 1)
            swap_right = nxt.number < f.number and f.number < (
                good[k + 2].number if k + 2 < len(good) else f.number + 1)
            # Equal to a neighbour: left for the duplicate report.
            repeats_neighbour = f.number in (prev.number, nxt.number)
            if (neighbours_fit and not fits_between
                    and not (swap_left or swap_right) and not repeats_neighbour):
                misreads.append((f.index, f.number))
                continue
        kept.append(f)
    good = kept
    inversions: list[tuple[int, int]] = []
    gaps: list[tuple[int, list[int]]] = []
    for a, b in zip(good, good[1:]):
        if b.number <= a.number:
            inversions.append((a.index, b.index))
        elif b.number > a.number + 1:
            if b.number // 1000 != a.number // 1000:
                continue          # a new chapter restarts the count; no gap
            missing = list(range(a.number + 1, b.number))
            between = b.index - a.index - 1
            if len(missing) > between:
                gaps.append((a.index, missing))
    seen: dict[int, list[int]] = {}
    for f in good:
        seen.setdefault(f.number, []).append(f.index)
    duplicates = [(n, idxs) for n, idxs in sorted(seen.items()) if len(idxs) > 1]
    return FolioAudit(len(good), len(folios), inversions, gaps, duplicates, misreads)


def fill_folio_gaps(folios: list[Folio]) -> tuple[dict[int, int], list[tuple], list[int]]:
    """
    Fill unprinted folios where the book's arithmetic supplies them.

    A run is filled only between confident anchors whose numbers differ by
    exactly the page count between them; otherwise it is refused. Nothing is
    extrapolated past the outermost anchors. Anchors are first cut to their
    longest strictly-increasing run, which drops misreads that agree with
    each other.

    Returns (number by page index,
             runs refused as (lo, hi, lo_no, hi_no),
             page indices whose readings were distrusted for breaking order).
    """
    known = {f.index: f.number for f in folios
             if f.confident and f.number is not None}
    idx = sorted(known)
    # longest strictly-increasing subsequence of the numbers in page order
    best_len = [1] * len(idx)
    prev = [-1] * len(idx)
    for i in range(len(idx)):
        for j in range(i):
            if known[idx[j]] < known[idx[i]] and best_len[j] + 1 > best_len[i]:
                best_len[i], prev[i] = best_len[j] + 1, j
    keep: set[int] = set()
    if idx:
        i = max(range(len(idx)), key=lambda k: best_len[k])
        while i != -1:
            keep.add(idx[i])
            i = prev[i]
    distrusted = [i for i in idx if i not in keep]
    known = {i: known[i] for i in keep}
    filled, refused = dict(known), []
    for lo, hi in zip(sorted(known), sorted(known)[1:]):
        if hi - lo < 2:
            continue                       # adjacent anchors leave no gap
        if known[hi] // 1000 != known[lo] // 1000:
            # The count restarts (Roman to Arabic, or a new chapter): no gap.
            continue
        if hi - lo != known[hi] - known[lo]:
            refused.append((lo, hi, known[lo], known[hi]))
            continue
        for i in range(lo + 1, hi):
            filled[i] = known[lo] + (i - lo)
    return filled, refused, distrusted
