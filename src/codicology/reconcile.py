"""Born-digital pages held to their own text: where the PDF's text layer is
the publisher's typesetting, its words replace the recogniser's word by
word inside runs both agree on, and words the reading passed over are put
back where the layer shows them standing in the line.
"""
from __future__ import annotations

import html
import json
import os
import re
import unicodedata
from PIL import Image
from collections import Counter
from .markup import _SETTING, _strip_tags
from .typography import C1_REPAIR


# What some layers write where they broke a line: "Air\x02borne".
_CONTROL = re.compile(r"[\x00-\x1f]")


# A layer's superscript figure ("⁴") where the page has <sup>4</sup> is the
# same figure; taking it would raise it twice and hide it from note linkers.
_FIGURES = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _raised_already(parts: list, k: int, mine: str, cand: str) -> bool:
    """Whether our figure MINE, in text node K, stands inside a <sup> and
    the layer's CAND is that figure in superscript characters."""
    if not (mine.isdigit() and cand != mine and cand.translate(_FIGURES) == mine):
        return False
    for j in range(k - 1, -1, -1):
        if parts[j].startswith("<"):
            if re.match(r"<sup\b", parts[j], re.I):
                return True
            if re.match(r"</sup\b|<(?:p|li|h\d|td|th|div)\b", parts[j], re.I):
                return False
        elif parts[j].strip():
            return False
    return False


# What a layer holds for a symbol-font glyph: a private-use code point or a
# control character, which no reader can show. Exception: WinAnsi
# punctuation bytes, which repair_c1_controls mends later.
_NO_GLYPH = re.compile("[\x7f-\x9f\ue000-\uf8ff\U000f0000-\U0010fffd]")


def _no_glyph(word: str) -> bool:
    """Whether a word of the layer holds a character nobody can print."""
    for m in _NO_GLYPH.finditer(word):
        meant = C1_REPAIR.get(m.group(0))
        if meant is None or not unicodedata.category(meant).startswith("P"):
            return True
    return False


# The recogniser's TeX markup (\text{rate}, S_3, \$) is setting too: a word
# that differs from the layer's only by it is the same word.
_MARKUP = re.compile(r"\\[A-Za-z]+|[\\_^{}]")


def _same_word(ours: str, layer: str) -> bool:
    """Whether two readings are one word set differently (see _SETTING and
    _MARKUP), allowing the first letter's case."""
    b = layer.translate(_SETTING)
    for a in (ours, _MARKUP.sub("", ours)):
        a = a.translate(_SETTING)
        if a and a[1:] == b[1:] and a[:1].lower() == b[:1].lower():
            return True
    return False


# At a page's edge, a word differing from the layer's only in quotes and
# dashes at its ends is still the same word. Inside a word a mark counts;
# a word of only dashes matches another such.
_EDGE_MARKS = "‘’‚‛'\"“”„‟′″«»—–‒−-"


# A control character in the layer may stand for one undecoded character or
# for none (a line break); every other character must agree.
def _same_through_controls(ours: str, layer: str) -> bool:
    pattern = "".join(".?" if _CONTROL.match(ch) else re.escape(ch)
                      for ch in layer)
    return bool(ours) and re.fullmatch(pattern, ours, re.S) is not None


def _same_but_its_marks(ours: str, layer: str) -> bool:
    a, b = ours.translate(_SETTING), layer.translate(_SETTING)
    if a == b:
        return False
    ca, cb = a.strip(_EDGE_MARKS), b.strip(_EDGE_MARKS)
    if ca or cb:
        return ca == cb
    dashes = "—–‒−-"
    return bool(ours) and bool(layer) and all(c in dashes for c in ours + layer)


# Two words of one length differing only in look-alike glyphs (o for 0, l
# for 1) are one word misread, even at a page's edge.
_LOOK_ALIKE = [set("0oO"), set("1lI|"), set("5S"), set("8B")]
LOOK_ALIKE_SHORTEST = 6     # a short word has too few letters to prove it


def _same_but_look_alikes(ours: str, layer: str) -> bool:
    if len(ours) != len(layer) or len(ours) < LOOK_ALIKE_SHORTEST \
            or ours == layer:
        return False
    return all(a == b or any(a in g and b in g for g in _LOOK_ALIKE)
               for a, b in zip(ours, layer))


def _figures_under_powers(ours, toks, parts, a0, a1, layer) -> list:
    """Figures dropped before a raised power: our "35ft" + <sup>2</sup>
    against the layer's "350ft2". (token, word) for each word to replace;
    [] where the run is not that throughout."""
    def joined(i):              # does token i run on into token i + 1?
        k, k2 = toks[i][0], toks[i + 1][0]
        return (k2 > k and toks[i][2] == len(parts[k]) and toks[i + 1][1] == 0
                and all(re.fullmatch(r"</?sup>", parts[j]) for j in range(k + 1, k2)))
    out, i = [], a0
    letters = lambda w: re.sub(r"\d", "", w)
    for word in layer:
        j = i
        while j + 1 < a1 and joined(j) and len("".join(ours[i:j + 1])) < len(word):
            j += 1
        whole, rest = "".join(ours[i:j + 1]), "".join(ours[i + 1:j + 1])
        if whole == word:
            pass
        elif j > i and rest and word.endswith(rest) \
                and re.search(r"\d", ours[i]) and ours[i][-1].isalnum() \
                and letters(word[:-len(rest)]) == letters(ours[i]) \
                and re.search(r"\d", word[:-len(rest)]):
            # a measure under its power, not a note call after a word
            out.append((i, word[:-len(rest)]))
        else:
            return []
        i = j + 1
    return out if i == a1 else []


# Words the layer prints that the reading skipped (a doubled word written
# once, a line skipped between look-alike words). Most layer-only runs are
# instead the typesetter's order (tables read across, running heads), so a
# run is put back only if all four hold:
#
#   three words agree on each side of the gap;
#   each word is a word or a figure (not "changehorizontal");
#   the layer has each word more often than the page does;
#   in the PDF each word follows the one before on its line, or opens the
#     next line.
PUT_BACK_ANCHOR = 3         # agreeing words wanted on each side of the gap


PUT_BACK_LONGEST = 40       # words


_VULGAR_SIGNS = "½¼¾⅓⅔⅛⅜⅝⅞"


_PRINTED_RUN = re.compile(r"[^\W_]+|[%s]" % _VULGAR_SIGNS)


def _printed_runs(words) -> list:
    """The lower-cased letter and figure runs of some words, as counted when
    asking whether a page has a word."""
    return [r.lower() for r in _PRINTED_RUN.findall(" ".join(words))]


def _layer_geometry(page_path: str) -> "list | None":
    """A typeset page's words in the PDF's own order as (word, left, bottom,
    right, top) in PDF points. None for a scan or with no PDF."""
    try:
        with open(page_path + ".source.json") as fh:
            src = json.load(fh)
        if src.get("facsimile") or src.get("scan"):
            return None
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_c
        textpage = pdfium.PdfDocument(src["pdf"])[src["page"]].get_textpage()
        words, cur = [], None
        for i in range(textpage.count_chars()):
            ch = chr(pdfium_c.FPDFText_GetUnicode(textpage.raw, i))
            if ch.isspace():
                if cur:
                    words.append(tuple(cur))
                cur = None
                continue
            if ch == "\x00":
                continue
            left, bottom, right, top = textpage.get_charbox(i)
            if cur is None:
                cur = [ch, left, bottom, right, top]
            else:
                cur[0] += ch
                cur[1], cur[2] = min(cur[1], left), min(cur[2], bottom)
                cur[3], cur[4] = max(cur[3], right), max(cur[4], top)
        if cur:
            words.append(tuple(cur))
        return words
    except Exception:
        return None


def _follows(a: tuple, b: tuple) -> bool:
    """Whether word b follows word a in a line of type, or opens the next line."""
    h = max(a[4] - a[2], b[4] - b[2], 1e-3)
    if min(a[4], b[4]) - max(a[2], b[2]) >= 0.5 * min(a[4] - a[2], b[4] - b[2]):
        # same line: a justified word space is up to ~2/3 the type height;
        # a table's gutter is more
        return -0.6 * h <= b[1] - a[3] <= 1.6 * h
    # the next line down, starting back towards the margin
    return b[4] <= a[2] + 0.3 * h and a[2] - b[4] <= 1.6 * h and b[1] < a[1]


def _stands_in_the_line(geometry: list, layer_words: list, b0: int,
                        b1: int) -> bool:
    """Whether layer_words[b0:b1], with a word each side, occurs once in the
    PDF with each word following the last."""
    printed = [g[0] for g in geometry]
    for lead in (2, 1):
        if b0 - lead < 0 or b1 + lead > len(layer_words):
            continue
        run = layer_words[b0 - lead:b1 + lead]
        at = [i for i in range(len(printed) - len(run) + 1)
              if printed[i:i + len(run)] == run]
        if len(at) == 1:
            first = at[0] + lead - 1
            return all(_follows(geometry[i], geometry[i + 1])
                       for i in range(first, first + (b1 - b0) + 1))
    return False


def reconcile_native_text(bodies: list[str], page_paths: list[str]) -> int:
    """
    Where a page's text is born-digital, defer to it word by word.

    The layer is the publisher's typesetting, so a disagreement is our error.
    Surya keeps everything structural; only a differing run of at most three
    words, bounded by agreed words and equal in length on both sides, is
    substituted. Returns the number of words substituted.

    At a page's first or last run the pairing is unproven (the layer's order
    is the typesetter's: folios first, headings last), so only the same word
    set differently is taken there.

    A control character in a layer word usually marks a line break inside
    it; a garbled word that is not the word it is paired with refuses its
    whole run (often a URL the layer holds as two words).

    Skipped words are put back (see PUT_BACK_ANCHOR), listed in
    reconcile_native_text.put_back and not counted.
    """
    import difflib

    changed = 0
    reconcile_native_text.unplaced.clear()
    reconcile_native_text.put_back.clear()
    vocabulary: "set | None" = None      # the book's own words, if asked for
    for pi, body in enumerate(bodies):
        if pi >= len(page_paths) or not body:
            continue
        base = page_paths[pi]
        if not os.path.exists(base + ".native"):
            continue
        try:
            with open(base + ".layer.txt", encoding="utf-8") as fh:
                layer_words = fh.read().split()
        except (OSError, Image.DecompressionBombError):
            # a large lossless page can trip Pillow's bomb guard, which is
            # not an OSError
            continue
        if len(layer_words) < 10:
            continue
        # split the html into tags and text nodes; tokens live in text nodes
        parts = re.split(r"(<[^>]+>)", body)
        toks: list[tuple[int, int, int, str]] = []   # (part, start, end, word)
        for k, part in enumerate(parts):
            if part.startswith("<"):
                continue
            for m in re.finditer(r"\S+", part):
                toks.append((k, m.start(), m.end(), html.unescape(m.group(0))))
        ours = [t[3] for t in toks]
        sm = difflib.SequenceMatcher(a=ours, b=layer_words, autojunk=False)
        subs: list[tuple[int, str]] = []
        puts: list[tuple[int, list]] = []    # (the word before, the words)
        ops = sm.get_opcodes()
        on_layer = on_page = geometry = None

        def agreed(n: int, step: int) -> int:
            """How many words in a row agree on that side of op n: equal,
            or the same word set the publisher's way."""
            count = 0
            n += step
            while 0 <= n < len(ops) and count < PUT_BACK_ANCHOR:
                kind, x0, x1, y0, y1 = ops[n]
                if kind != "equal" and not (
                        kind == "replace" and x1 - x0 == y1 - y0
                        and all(_same_word(a, b) for a, b in
                                zip(ours[x0:x1], layer_words[y0:y1]))):
                    break
                count += x1 - x0
                n += step
            return count

        for n, (tag, a0, a1, b0, b1) in enumerate(ops):
            if tag == "insert" and 0 < a0 < len(ours) \
                    and toks[a0 - 1][0] == toks[a0][0]:
                words = layer_words[b0:b1]
                printed = _printed_runs(words)
                passed_over = (
                    b1 - b0 <= PUT_BACK_LONGEST and bool(printed)
                    and not any(_CONTROL.search(w) or _no_glyph(w)
                                for w in words)
                    and agreed(n, -1) >= PUT_BACK_ANCHOR
                    and agreed(n, +1) >= PUT_BACK_ANCHOR)
                if passed_over:
                    from .adjudicate import _is_word, fold_word
                    for run in printed:
                        if run.isdigit() or run in _VULGAR_SIGNS \
                                or _is_word(fold_word(run)):
                            continue
                        if vocabulary is None:
                            vocabulary = {
                                fold_word(w) for b in bodies for w in
                                re.findall(r"[^\W\d_]+", _strip_tags(b))}
                        if fold_word(run) not in vocabulary:
                            passed_over = False
                            break
                if passed_over:
                    if on_layer is None:
                        on_layer = Counter(_printed_runs(layer_words))
                        on_page = Counter(_printed_runs(ours))
                    wanted = Counter(printed)
                    passed_over = all(on_layer[r] - on_page[r] >= c
                                      for r, c in wanted.items())
                if passed_over:
                    if geometry is None:
                        geometry = _layer_geometry(base) or []
                    passed_over = bool(geometry) and _stands_in_the_line(
                        geometry, layer_words, b0, b1)
                if passed_over:
                    puts.append((a0 - 1, words))
                    on_page.update(printed)
                    reconcile_native_text.put_back.append(
                        (pi, " ".join(ours[max(0, a0 - 3):a0]),
                         " ".join(words), " ".join(ours[a0:a0 + 3])))
                elif b1 - b0 <= 2 and any(
                        ch.isdigit() or ch in _VULGAR_SIGNS
                        for w in words for ch in w):
                    # a figure that could not be put back: reported only
                    reconcile_native_text.unplaced.append(
                        (pi, " ".join(ours[max(0, a0 - 2):a0]),
                         " ".join(words), " ".join(ours[a0:a0 + 2])))
            if tag == "replace" and a1 - a0 > b1 - b0 and 0 < a0 \
                    and a1 < len(ours) and a1 - a0 <= 3 * (b1 - b0):
                subs += _figures_under_powers(ours, toks, parts, a0, a1,
                                              layer_words[b0:b1])
                continue
            if tag != "replace" or (a1 - a0) != (b1 - b0) or (a1 - a0) > 3:
                continue
            run = list(zip(range(a0, a1), layer_words[b0:b1]))
            # A garbled layer word that is not our word refuses its run.
            if any(_CONTROL.search(cand)
                   and not any(_same_word(ours[ti], w) for w in (
                       _CONTROL.sub("", cand), _CONTROL.sub("-", cand)))
                   and not _same_through_controls(ours[ti], cand)
                   for ti, cand in run):
                continue
            # The pairing is unproven at the page's first or last run.
            open_side = a0 == 0 or a1 == len(ours)
            for ti, cand in run:
                if _CONTROL.search(cand):
                    continue
                if _no_glyph(cand) and not _no_glyph(ours[ti]):
                    continue
                # Case-only differences stay ours: the layer stores small
                # capitals lowercase (McKinnon, CONCLUSION). A difference in
                # the first letter only is a sentence boundary, which the
                # layer knows better, except on a one-letter word.
                mine = ours[ti]
                if _raised_already(parts, toks[ti][0], mine, cand):
                    continue
                if mine.lower() == cand.lower() and (
                        len(mine) == 1 or mine[1:] != cand[1:]):
                    continue
                if open_side and not (_same_word(mine, cand)
                                      or _same_but_its_marks(mine, cand)
                                      or _same_but_look_alikes(mine, cand)):
                    continue
                if mine != cand:
                    subs.append((ti, cand))
        if not subs and not puts:
            continue
        # Applied from the back, so recorded offsets stay valid.
        edits = [(toks[ti][0], toks[ti][1], toks[ti][2], html.escape(word))
                 for ti, word in subs]
        # A look-alike correction to a link's text is carried into its href.
        # Others are not: a layer breaks long addresses in two, and carrying
        # the first half cut the address short.
        tags: dict[int, str] = {}
        for ti, word in subs:
            if not _same_but_look_alikes(ours[ti], word):
                continue
            k = toks[ti][0]
            tag = tags.get(k - 1, parts[k - 1] if k else "")
            old_word = html.escape(ours[ti])
            if tag.startswith("<a ") and re.search(
                    r'href="[^"]*' + re.escape(old_word), tag):
                tags[k - 1] = tag.replace(old_word, html.escape(word))
        edits += [(k, 0, len(parts[k]), tag) for k, tag in tags.items()]
        edits += [(toks[ti][0], toks[ti][2], toks[ti][2],
                   " " + html.escape(" ".join(words))) for ti, words in puts]
        for k, a, z, new in sorted(edits, reverse=True):
            parts[k] = parts[k][:a] + new + parts[k][z:]
        changed += len(subs)
        bodies[pi] = "".join(parts)
    return changed


# Figures the layer prints between two of our words that could not be put
# back; listed at build time for a human, since a figure is what a reader
# acts on.
reconcile_native_text.unplaced = []



reconcile_native_text.put_back = []
