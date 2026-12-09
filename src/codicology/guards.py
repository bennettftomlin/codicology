"""The guards between what the recogniser said and the book: a reading that
loops, counts where the page prints a table, contradicts the page's text
layer, or has no witness to vouch for it; and a page dropped as blank that
only failed to be read.
"""
from __future__ import annotations

import cv2
import difflib
import functools
import html
import os
import re
from PIL import Image
from collections import Counter
from . import switches, witness
from .markup import _strip_tags
from .model import PageItem


# A generative recogniser invents on a page it cannot read, and the damaging
# inventions loop. Looping is the signal used: ink-based tests condemned real
# pages, since ink varies more across typefaces and scans than invention does.
# Short inventions that do not loop are an accepted blind spot.
DEGENERATE_REP6 = 0.4        # real pages measured at most 0.14


def _repeated_six_gram_share(text: str) -> float:
    """How much of the text is six-word runs that occur more than once."""
    w = re.findall(r"[a-z0-9]{2,}", text.lower())
    if len(w) < 40:
        return 0.0
    six = [" ".join(w[i:i + 6]) for i in range(len(w) - 5)]
    counts: dict[str, int] = {}
    for g in six:
        counts[g] = counts.get(g, 0) + 1
    return sum(v for v in counts.values() if v > 1) / max(1, len(six))


def _page_ink(image) -> float:
    """Fraction of the page clearly darker than its paper, border excluded
    (a photographed page's border holds the desk and the book's shadow)."""
    import numpy as np
    a = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = a.shape
    a = a[int(h * .06):int(h * .94), int(w * .06):int(w * .94)]
    if a.size == 0:
        return 1.0
    return float((a < np.percentile(a, 90) - 40).mean())


# But paper repeats too (facing pages, restated exercise stems). A loop repeats
# MORE than the page, so a looping reading passes when a witness that cannot
# loop (the text layer if it can testify, else the classical reader) holds the
# same repeats and the reading is about as long as the witness.
#
# Excess: share of the reading's six-word runs that are copies beyond the
# witness's count of that run. The length band catches a loop that cut the
# page short and hid its few copies among repeats the page really prints.
# Genuine readings: excess up to 0.023 (p99), length 0.94-1.06 of the layer;
# loops run to a token budget measure 0.395 and up.
LOOP_MAX_EXCESS = 0.15


LOOP_LENGTH_BAND = (0.85, 1.2)


def _six_word_runs(text: str) -> "Counter[str]":
    w = re.findall(r"[a-z0-9]{2,}", text.lower())
    return Counter(" ".join(w[i:i + 6]) for i in range(len(w) - 5))


def _repeats_are_on_the_page(text: str, witness: str) -> bool:
    """Whether a witness that cannot loop repeats what this reading repeats."""
    ours, theirs = _six_word_runs(text), _six_word_runs(witness)
    total = sum(ours.values())
    if not total:
        return False
    excess = sum(max(0, c - max(theirs.get(g, 0), 1))
                 for g, c in ours.items() if c > 1) / total
    words = lambda s: len(re.findall(r"[a-z]{3,}", s.lower()))
    ratio = words(text) / max(1, words(witness))
    lo, hi = LOOP_LENGTH_BAND
    return excess < LOOP_MAX_EXCESS and lo <= ratio <= hi


def _page_witness(page_path: str) -> "str | None":
    """The page's own account of its words: its text layer where that can
    testify, else what the classical reader makes of it; None if neither."""
    if _layer_can_testify(page_path):
        with open(page_path + ".layer.txt", encoding="utf-8") as fh:
            return fh.read()
    return witness._classical_text(page_path)


def _looks_fabricated(items, image, page_path: "str | None" = None
                      ) -> str | None:
    """Why this reading is suspect, or None if it looks like a real one."""
    text = " ".join(_strip_tags(it.html) for it in items
                    if it.html and not it.is_furniture).strip()
    if not text:
        return None                      # an empty read is the other guard's
    if _repeated_six_gram_share(text) >= DEGENERATE_REP6:
        witness = _page_witness(page_path) if page_path else None
        if witness and _repeats_are_on_the_page(text, witness):
            return None
        return "text loops on itself"
    return None


# A generative reader also invents tables that only count (integers each the
# same as the last or one more, and little else). The loop guard cannot see
# them (every six-word run is unique) and such pages rarely have layer enough
# for the layer guard. Since paper counts too (answer keys, numbered blanks),
# the shape only accuses: the table is kept if either witness, layer or
# classical reader, prints the count. Either alone goes missing on real pages.
COUNT_MIN_INTEGERS = 30


COUNT_MIN_STEPS = 0.9        # of consecutive integers: the same, or one more


COUNT_MAX_SAID = 0.1         # distinct other cells, per integer


COUNT_MIN_WITNESSED = 0.5    # of the count's values, on the better witness


_TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)


_TABLE_CELL = re.compile(r"<t[dh]\b[^>]*?(?:/>|>(.*?)</t[dh]>)", re.S | re.I)


_BARE_INTEGER = re.compile(r"[0-9]{1,5}")


_STANDALONE_INTEGER = re.compile(r"(?<![0-9])[0-9]{1,5}(?![0-9])")


def _count_in_table(table_html: str) -> "list[int] | None":
    """The integers a table counts through, if counting is all it does."""
    cells = [" ".join(_strip_tags(c).split())
             for c in _TABLE_CELL.findall(table_html)]
    numbers = [int(c) for c in cells if _BARE_INTEGER.fullmatch(c)]
    if len(numbers) < COUNT_MIN_INTEGERS:
        return None
    steps = sum(1 for a, b in zip(numbers, numbers[1:]) if 0 <= b - a <= 1)
    if steps < COUNT_MIN_STEPS * (len(numbers) - 1):
        return None
    said = {c for c in cells if c and not _BARE_INTEGER.fullmatch(c)}
    if len(said) > COUNT_MAX_SAID * len(numbers):
        return None
    return numbers


def _count_is_on_the_page(numbers: "list[int]", page_path: str) -> bool:
    """Whether the text layer (whatever its size) or the classical reader
    prints the count this table makes."""
    count = set(numbers)

    def holds(witness: "str | None") -> bool:
        if not witness:
            return False
        seen = {int(n) for n in _STANDALONE_INTEGER.findall(witness)}
        return len(count & seen) >= COUNT_MIN_WITNESSED * len(count)

    try:
        with open(page_path + ".layer.txt", encoding="utf-8") as fh:
            if holds(fh.read()):
                return True
    except OSError:
        pass
    return holds(witness._classical_text(page_path))


def drop_counting_tables(items: "list[PageItem]",
                         page_path: "str | None" = None
                         ) -> "tuple[list[PageItem], list[int]]":
    """Items without the tables that only count, and the size of each dropped.

    Only the table goes; the rest of the page is left to the page-level
    guards. Runs at assembly, so cached readings are judged like fresh ones.
    With no page or no witness that holds the count, the table is refused.
    """
    out, dropped = [], []
    for it in items:
        if it.is_furniture or not it.html or "<table" not in it.html.lower():
            out.append(it)
            continue

        def judge(m: "re.Match") -> str:
            numbers = _count_in_table(m.group(0))
            if numbers is None or (
                    page_path and _count_is_on_the_page(numbers, page_path)):
                return m.group(0)
            dropped.append(len(numbers))
            return ""

        kept = _TABLE.sub(judge, it.html)
        if kept == it.html:
            out.append(it)
        elif it.figure is not None or _strip_tags(kept) \
                or re.search(r"<(?:img|svg|math)\b", kept, re.I):
            out.append(it._replace(html=kept))
    return out, dropped


# Below this share of our words in the page's text layer, the reading is of
# something else. The word floor keeps the rule off pages too short to judge.
LAYER_MIN_OVERLAP = 0.2


LAYER_MIN_WORDS = 40


# A scanner's OCR layer can mangle whole words, so shared words cannot tell a
# mangled copy from another page; letters in order can. A reading refused on
# words passes when this share of its letters lines up with the layer's in
# runs of four or more (readings of the wrong page measured below 0.25).
# Rescue only: as a rule it would condemn real pages.
LAYER_MIN_ALIGNED = 0.3


def _layer_alignment(text: str, layer: str, cap: int = 5000) -> float:
    """Share of the reading's letters that line up, in order, with the layer's."""
    ours = re.sub(r"[^a-z]", "", text.lower())[:cap]
    theirs = re.sub(r"[^a-z]", "", layer.lower())[:cap]
    if not ours:
        return 0.0
    blocks = difflib.SequenceMatcher(None, ours, theirs,
                                     autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= 4) / len(ours)


# A layer most of whose words are not words (a font whose text comes out
# letter-shifted) is no witness, and nothing to restore a page from.
LAYER_MIN_SPOKEN = 0.5


# Judged by vowels, not a dictionary, so other languages pass: nearly every
# real word of three letters or more holds a vowel; shifted letters often do
# not. Only Latin-alphabet words count.
_LATIN_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{3,}")
_VOWEL = re.compile(r"[AEIOUYaeiouyÀ-ÆÈ-ÏÒ-ÖØ-Ýà-æè-ïò-öø-ýÿ]")


def _layer_speaks(layer: str) -> bool:
    words = _LATIN_WORD.findall(layer)
    if len(words) < 10:
        return True
    voiced = sum(bool(_VOWEL.search(w)) for w in words)
    return voiced / len(words) >= 1 - LAYER_MIN_SPOKEN / 2


def _contradicts_layer(items, page_path: str) -> str | None:
    """Why this reading disagrees with the page's own text layer, or None."""
    try:
        with open(page_path + ".layer.txt", encoding="utf-8") as fh:
            layer = fh.read()
    except OSError:
        return None                        # no layer, no witness: not guilt
    words = re.findall(r"[a-z]{3,}", " ".join(
        _strip_tags(it.html) for it in items if it.html).lower())
    # The floor counts words read, not distinct ones: a floor on distinct words
    # would wave through inventions that repeat a few words many times.
    if len(words) < LAYER_MIN_WORDS:
        return None
    ours = set(words)
    theirs = set(re.findall(r"[a-z]{3,}", layer.lower()))
    # A sparse layer cannot testify; the classical witness takes such pages.
    if len(theirs) < LAYER_MIN_WORDS or not _layer_speaks(layer):
        return None
    if len(ours & theirs) / len(ours) < LAYER_MIN_OVERLAP:
        body = " ".join(_strip_tags(it.html) for it in items
                        if it.html and not it.is_furniture)
        if _layer_alignment(body, layer) >= LAYER_MIN_ALIGNED:
            return None
        return "reads nothing like the page's own text layer"
    return None


# Handwriting and badly scanned pages come back as fluent invented text that
# neither loops nor meets a layer. The recogniser's low confidence raises the
# question (alone it also accuses short pages and some honest print); a
# witness answers it. An unvouched page is shown as a picture of itself, with
# any block a witness reads nearly word for word printed beneath it.
UNSURE_CONFIDENCE = 0.93


UNSURE_MIN_WORDS = 30


VOUCHED_SHARE = 0.6


BLOCK_VOUCHED = 0.9


BLOCK_MIN_WORDS = 4


_WITNESS_WORD = re.compile(r"[a-z]{3,}")


def _share_witnessed(text: str, witness: "str | None") -> float:
    """How much of a reading, word for word, a witness also reads."""
    ours = Counter(_WITNESS_WORD.findall(text.lower()))
    total = sum(ours.values())
    if not total or not witness:
        return 0.0
    theirs = Counter(_WITNESS_WORD.findall(witness.lower()))
    return sum(min(n, theirs.get(w, 0)) for w, n in ours.items()) / total


def unvouched_reading(items, page_path: "str | None",
                      questioned: bool = False
                      ) -> "tuple[float, float, list] | None":
    """(confidence, best witness's share, blocks a witness reads word for
    word) for a page whose words no witness stands behind as a whole; None if
    vouched for or nothing to judge by.

    A `questioned` page already had a counting table refused, so confidence
    and length are ignored and a witness decides; with nothing left it is
    unvouched too, and shown rather than shipped empty."""
    said = [it for it in items if it.html and not it.is_furniture]
    confs = [it.conf for it in said if it.conf is not None]
    if not page_path or (not confs and not questioned):
        return None
    conf = sum(confs) / len(confs) if confs else 0.0
    if conf >= UNSURE_CONFIDENCE and not questioned:
        return None
    text = " ".join(_strip_tags(it.html) for it in said)
    if not questioned and len(text.split()) < UNSURE_MIN_WORDS:
        return None
    if questioned and not _WITNESS_WORD.search(text.lower()):
        return conf, 0.0, []
    layer = None
    try:
        with open(page_path + ".layer.txt", encoding="utf-8") as fh:
            layer = fh.read()
    except OSError:
        pass
    if not witness.witness_available():
        if not _layer_can_testify(page_path):
            switches.UNWITNESSED["fabrication"] += 1
            return None                 # nobody to ask: not guilt
        witnesses = [layer]
    else:
        witnesses = [layer, witness._classical_text(page_path)]
    best = max(_share_witnessed(text, w) for w in witnesses)
    if best >= VOUCHED_SHARE:
        return None
    borne_out = []
    for it in said:
        words = _strip_tags(it.html)
        if len(_WITNESS_WORD.findall(words.lower())) >= BLOCK_MIN_WORDS and max(
                _share_witnessed(words, w) for w in witnesses) >= BLOCK_VOUCHED:
            borne_out.append(it)
    return conf, best, borne_out


def _page_picture(page_path: str) -> "PageItem | None":
    """The whole page as the one picture on it."""
    try:
        with Image.open(page_path) as im:
            return PageItem(figure=im.convert("RGB").copy(), label="Picture",
                            box=(0.0, 0.0, 1.0, 1.0), whole_page=True)
    except Exception:
        return None


def _native_layer_body(page_path: str) -> "list[PageItem] | None":
    """
    The page rebuilt from its own born-digital text, or None where there is
    none (a scan, a photograph, an empty layer).

    Last resort when every reading of a native page fails the guards; a
    failed scan stays unread instead. Leading watermark and folio lines
    (a URL, a bare number) are dropped.
    """
    if not os.path.exists(page_path + ".native"):
        return None
    try:
        with open(page_path + ".layer.txt", encoding="utf-8") as fh:
            layer = fh.read()
    except OSError:
        return None
    lines = [ln.strip() for ln in layer.splitlines() if ln.strip()]
    while lines and (re.fullmatch(r"[0-9ivxlc]+", lines[0].lower())
                     or "http" in lines[0].lower()):
        lines.pop(0)
    text = " ".join(lines)
    if len(text) < 40 or not _layer_speaks(text):
        return None
    return [PageItem(html=f"<p>{html.escape(text)}</p>")]


def _layer_can_testify(page_path: str) -> bool:
    """Whether the page has a text layer rich enough to judge a reading."""
    try:
        with open(page_path + ".layer.txt", encoding="utf-8") as fh:
            layer = fh.read()
        return len(re.findall(r"[a-z]{3,}", layer.lower())) \
            >= LAYER_MIN_WORDS and _layer_speaks(layer)
    except OSError:
        return False


# Words on visually blank paper are show-through or invention, not text.
# The word floor keeps very short real pages (a dedication) out of reach,
# since their ink can match a blank leaf's. Deliberately no upper bound on
# words: long inventions on blank versos happen.
PHANTOM_MIN_WORDS = 10


PHANTOM_CORE_INK = 0.001


def _reads_as_empty(text: str) -> bool:
    """No text at all, or nothing but the recogniser's own bracketed asides
    (surya writes "[Faded text block, ...]" on unreadable regions)."""
    if not text.strip():
        return True
    # A bare arabic number is a leaked folio. Not roman numerals: "vi" may be
    # a part divider's whole content.
    if re.fullmatch(r"[0-9]{1,4}", text.strip()):
        return True
    unbracketed = re.sub(r"\[[^][]*\]", " ", text)
    # Any letter or digit in any script, not just ASCII.
    return not any(ch.isalnum() for ch in unbracketed)


@functools.lru_cache(maxsize=None)
def _page_core_ink(page_path: str) -> "float | None":
    """Black-hat ink fraction over the inner 70% of the page.

    The crop skips thumbs, edge shadow and desk. Show-through sits far below
    40 grey levels of local contrast at any scale; pressed ink clears it.
    """
    img = cv2.imread(page_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape[:2]
    core = img[int(h * .15):int(h * .85), int(w * .15):int(w * .85)]
    if core.size == 0:
        return None
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    hat = cv2.morphologyEx(core, cv2.MORPH_BLACKHAT, k)
    return float((hat > 40).mean())


def _phantom_blank_pages(page_paths, texts, has_figure, skip=frozenset()):
    """Pages whose sparse reading is show-through, by two agreeing witnesses.

    The empty-page gate only questions pages with no text. Here the paper
    must hold essentially no ink AND the classical reader must find nothing;
    tesseract alone goes silent on faint real pages. Pages with a figure are
    never questioned. With no witness installed nothing is convicted.
    """
    out = set()
    for i, path in enumerate(page_paths):
        if i in skip or has_figure[i]:
            continue
        words = len(re.findall(r"[A-Za-z]{2,}", texts[i]))
        if words < PHANTOM_MIN_WORDS:
            continue
        ink = _page_core_ink(path)
        if ink is None or ink >= PHANTOM_CORE_INK:
            continue
        n = witness._classical_word_count(path, min_len=3)
        if n is None:
            switches.UNWITNESSED["fabrication"] += 1
            continue
        if n == 0:
            out.add(i)
    return out


def _reading_agrees(a_items, b_items) -> float:
    """Word-set agreement between two readings of one page."""
    def ws(items):
        return set(re.findall(r"[a-z]{3,}", " ".join(
            _strip_tags(it.html) for it in items if it.html).lower()))
    wa, wb = ws(a_items), ws(b_items)
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / max(1, len(wa | wb))
