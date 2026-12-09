"""Running heads and feet: the lines a book repeats at the edge of its pages,
set aside from the text wherever the layout or the book's own repetition
shows them for what they are, and read for the chapters they name.
"""
from __future__ import annotations

import difflib
import html
import re
from typing import NamedTuple
from .folios import parse_folio
from .markup import RUNNING_HEAD_MAX_CHARS, _SETTING, _strip_tags
from .model import Page, PageItem


# A running head the layout pass missed, known by shape: a short line with a
# page number at one end. Only a page's first and last fragments are examined.
RUNNING_HEAD = re.compile(r"""
    ^\s*(?: \d{1,3}\s*[•·|:]          # "28 • Citadel of Sin"
         |  \d{1,3}\s*$               # a bare folio on its own line
    )""", re.X)


RUNNING_FOOT = re.compile(r"[•·|:]\s*\d{1,3}\s*$")   # "Chapter 13 • 199"


# Pages that must carry the same picture before it is decoration, not a
# figure. Two can be content shown twice; three is a pattern.
FURNITURE_PAGES = 3


def strip_running_heads(items: list[PageItem]) -> list[PageItem]:
    """Drop the running head and folio the layout pass missed from the ends
    of a page."""
    if not items:
        return items
    keep = list(items)
    for end in (0, -1):
        while keep:
            item = keep[end]
            if item.figure is not None or item.is_caption:
                break
            text = _strip_tags(item.html).strip()
            if not text or len(text) > RUNNING_HEAD_MAX_CHARS:
                break
            # Either shape can appear at either end.
            if not (RUNNING_HEAD.match(text) or RUNNING_FOOT.search(text)):
                break
            keep.pop(end)
    return keep


def head_shape(text: str) -> str:
    """A running head with its folio masked, so every page's is one shape."""
    masked = re.sub(r"\d+", "#", " ".join(text.split()))
    return re.sub(r"[^A-Za-z#]+", " ", masked).strip().lower()


# A block with nothing block-level inside it, so it never swallows a figure,
# list or table.
_LEAF_BLOCK = (r"<(p|h[1-6])\b[^>]*>"
               r"(?:(?!</?(?:p|h[1-6]|figure|div|table|ul|ol|blockquote)\b).)*?"
               r"</\1>")


_FIRST_LEAF = re.compile(r"\A\s*" + _LEAF_BLOCK, re.S)


_LAST_LEAF = re.compile(_LEAF_BLOCK + r"\s*\Z", re.S)


# A head fused by a <br/> into the same paragraph as the first line of prose.
_INLINE = r"(?:(?!<br\s*/?>|</?(?:p|h[1-6]|figure|div|table|ul|ol|blockquote)\b).)*?"


_FIRST_FUSED = re.compile(r"\A\s*<(?:p|h[1-6])\b[^>]*>(" + _INLINE
                          + r")(<br\s*/?>\s*)", re.S)


_LAST_FUSED = re.compile(r"(\s*<br\s*/?>)(" + _INLINE
                         + r")</(?:p|h[1-6])>\s*\Z", re.S)


_OPENS_HEADING = re.compile(r"\A\s*<h[1-6]\b")


_ENDS_HEADING = re.compile(r"</h[1-6]>\s*\Z")


# Whole blocks are tried before fused heads, so a page with both is read
# as the former.
_HEAD_SITES = ((_FIRST_LEAF, True, False), (_LAST_LEAF, False, False),
               (_FIRST_FUSED, True, True), (_LAST_FUSED, False, True))


# A running head with no folio is known by rhythm: the same line opening
# pages with never more than this many pages between sightings.
HEAD_CADENCE = 2


def _head_site(body: str, pattern, at_top: bool, fused: bool):
    """The span a running head at this site would be cut from, and its text,
    or None where the page has no such block."""
    m = pattern.search(body)
    if m is None:
        return None
    if fused:
        # the head is one group and the break the other; the span to cut
        # covers both, so the paragraph closes up behind it
        return ((m.start(1), m.end(2)),
                " ".join(_strip_tags(m.group(1 if at_top else 2)).split()))
    return (m.start(), m.end()), " ".join(_strip_tags(m.group(0)).split())


def _head_key(text: str) -> str:
    """One line however each page happens to set it: case, the setting of
    its quotes and dashes, and its spacing aside."""
    return " ".join(text.translate(_SETTING).split()).casefold()


def _head_runs(bodies: list[str], page_furniture: list[list[str]]) -> dict:
    """{(line, page): (sightings in its run, the run's first page)} for every
    short line that opens a page, or that the layout called furniture there,
    split into runs wherever more than HEAD_CADENCE pages pass without it."""
    seen: dict[str, set] = {}
    for i, texts in enumerate(page_furniture):
        for t in texts:
            seen.setdefault(_head_key(t), set()).add(i)
    for i, body in enumerate(bodies):
        for site in _HEAD_SITES:
            if not site[1]:
                continue
            hit = _head_site(body, *site)
            if hit and hit[1] and len(hit[1]) <= RUNNING_HEAD_MAX_CHARS:
                seen.setdefault(_head_key(hit[1]), set()).add(i)
    runs = {}
    for key, pages in seen.items():
        pages = sorted(pages)
        start = 0
        for k in range(1, len(pages) + 1):
            if k < len(pages) and pages[k] - pages[k - 1] <= HEAD_CADENCE:
                continue
            for p in pages[start:k]:
                runs[(key, p)] = (k - start, pages[start])
            start = k
    return runs


def _interrupts_a_sentence(before: str, rest: str) -> bool:
    """Whether a line at the head of a page stands inside a sentence: the
    page before ends mid-paragraph and the paragraph after goes on in lower
    case. Such a line is never its own heading."""
    last = _LAST_LEAF.search(before)
    first = _FIRST_LEAF.search(rest)
    if last is None or first is None or last.group(1) != "p" \
            or first.group(1) != "p":
        return False
    tail = _strip_tags(last.group(0)).split()
    head = _strip_tags(first.group(0)).strip()
    # The page must stop on a word: after an address or a figure a lower-case
    # line (an index entry) interrupts nothing.
    return bool(tail and head) and head[0].islower() \
        and re.fullmatch(r"[(\[“‘\"']?[^\W\d_][\w’'-]*[,-]?", tail[-1]) is not None


def _worded_head(text: str) -> bool:
    """Whether a line of page furniture carries words, as a running head
    does. A designation ("SWM 6-77": one short capitalised word beside a
    figure) does not, and its page may still have a running head."""
    text = html.unescape(text)
    words = [w for w in re.findall(r"[A-Za-z]+", text)
             if not re.fullmatch(r"[ivxlcdm]+", w, re.I)]
    if not any(len(w) >= 3 for w in words):
        return False
    longer = [w for w in words if len(w) >= 2]
    return not (len(longer) == 1 and len(longer[0]) <= 3
                and longer[0].isupper() and re.search(r"\d", text))


def strip_missed_running_heads(bodies: list[str],
                               page_furniture: list[list[str]],
                               pages: "list | None" = None
                               ) -> list[tuple[int, str]]:
    """
    Drop the running heads the layout pass called content, and say which.

    The layout labels the same head furniture on some pages and a heading on
    others, so only recurrence tells. A line with a folio is taken when its
    shape appears as furniture on FURNITURE_PAGES pages, unless the block
    beside it is a heading (a chapter's opening page prints no running head).

    A line with no folio needs rhythm (see HEAD_CADENCE), at the head of the
    page only, FURNITURE_PAGES sightings besides the run's first page (the
    section's own heading, which stays), and not on a page whose furniture
    already carries words.

    Given the pages, the head is cut from their blocks (Page.cut), so its
    label goes with it rather than passing to the next paragraph.
    """
    census: dict[str, int] = {}
    for texts in page_furniture:
        for t in texts:
            s = head_shape(t)
            if s:
                census[s] = census.get(s, 0) + 1
    removed: list[tuple[int, str]] = []
    if not census:
        return removed
    runs = _head_runs(bodies, page_furniture)
    # A page whose furniture already carries words has its running head.
    has_head = [any(_worded_head(t) for t in texts)
                for texts in page_furniture]
    has_head += [False] * (len(bodies) - len(has_head))
    for i, body in enumerate(bodies):
        for pattern, at_top, fused in _HEAD_SITES:
            site = _head_site(body, pattern, at_top, fused)
            if site is None:
                continue
            cut, text = site
            if not text or len(text) > RUNNING_HEAD_MAX_CHARS:
                continue
            if parse_folio(text) is not None:
                if census.get(head_shape(text), 0) < FURNITURE_PAGES:
                    continue
            else:
                n, first = runs.get((_head_key(text), i), (0, i))
                if not at_top:
                    continue
                if first == i or n - 1 < FURNITURE_PAGES or has_head[i]:
                    # Not seen often enough, or the run's first sighting:
                    # still a head where it interrupts a sentence.
                    if n < FURNITURE_PAGES or fused or i == 0 or \
                            not _interrupts_a_sentence(bodies[i - 1],
                                                       body[cut[1]:]):
                        continue
            rest = body[cut[1]:] if at_top else body[:cut[0]]
            if not fused and \
                    (_OPENS_HEADING if at_top else _ENDS_HEADING).search(rest):
                continue
            left = body[:cut[0]] + body[cut[1]:]
            # Not from an otherwise empty leaf: the blank pass would then
            # delete the page and its page-list anchor.
            if "<img" not in left and not _strip_tags(left).strip():
                continue
            if pages is not None and i < len(pages) \
                    and pages[i].render() == body:
                # a fused head leaves the rest of its block
                pages[i].cut(*cut)
            body = left
            bodies[i] = body
            removed.append((i, text))
    return removed


class Chapter(NamedTuple):
    """A chapter as the running heads describe it: a title and the span of
    pages that carried it."""
    title: str
    start: int           # first page index whose head named this chapter
    end: int             # last such page, inclusive


def head_title(line: str) -> str:
    """A running head with its folio, at either end, and the separator
    taken off."""
    t = html.unescape(" ".join((line or "").split()))
    t = re.sub(r"^\d{1,3}\s*[•·|:.\-–—]*\s*", "", t)
    t = re.sub(r"\s*[•·|:.\-–—]*\s*\d{1,3}$", "", t)
    # A bare roman numeral is a front-matter folio, not a chapter called vi.
    if re.fullmatch(r"(?i)[ivxlcdm]{1,7}", t):
        return ""
    return " ".join(t.strip(" •·|:.-–—").split())


def _same_head(a: str, b: str) -> bool:
    """Whether two lines are the same running head read twice, allowing for
    misreadings, which would otherwise split a chapter."""
    if not a or not b:
        return False
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    # One substituted letter fails the ratio test on a short title.
    if len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.90


# Heads that change on nearly every page are marginal notes or contributors'
# names, not chapters.
CHAPTER_RUN_MIN_MEAN = 4.0


# What a running head can say that is not a chapter's name (a date, a bare
# "Chapter"). Such runs pass the structural guards and would keep the printed
# contents from being consulted.
_NOT_A_CHAPTER_NAME = re.compile(
    r"^(chapter|part|section|book|volume|appendix|figure|table|page|"
    r"continued|cont|contents|table of contents|index of contents)$"
    r"|^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{1,4}$"
    r"|^[\d\s./–—-]+$"
    # a scan's margins can carry the archive's URL on every page
    r"|.*(https?://|www\.)", re.I)


def chapters_from_furniture(page_furniture: list[list[str]]
                            ) -> "tuple[list[Chapter], dict]":
    """The book's chapters, as its own running heads report them.

    The constant head stream (usually the book's title on versos) is set
    aside, and what varies is the chapter. A parsed contents page outranks
    this.

    Returns (chapters, stats). An empty list means the heads did not
    describe chapters.
    """
    n = len(page_furniture)
    stats = {"pages": n, "with_head": 0, "runs": 0, "mean_run": 0.0,
             "refused": ""}
    if n < 8:
        stats["refused"] = "too few pages"
        return [], stats
    titles = [[head_title(t) for t in (page or [])] for page in page_furniture]
    flat = [t for page in titles for t in page if t]
    if not flat:
        stats["refused"] = "no running heads carry text"
        return [], stats
    # The title stream is known by spread, not frequency alone (a long chapter
    # can be most frequent). If no head spans the book, every head is a chapter.
    from collections import Counter
    seed = Counter(flat).most_common(1)[0][0]
    seen_at = [i for i, page in enumerate(titles)
               if any(_same_head(t, seed) for t in page if t)]
    spans_book = (seen_at and
                  (seen_at[-1] - seen_at[0] + 1) >= 0.6 * n)
    varying: list[str | None] = []
    for page in titles:
        rest = [t for t in page
                if t and not (spans_book and _same_head(t, seed))]
        varying.append(rest[0] if rest else None)
    stats["with_head"] = sum(1 for v in varying if v)
    if stats["with_head"] < 4:
        stats["refused"] = "no second head stream (the head is the title)"
        return [], stats
    # A page with no chapter head does not end a chapter.
    runs: list[list] = []
    for i, v in enumerate(varying):
        if v is None:
            continue
        if runs and _same_head(runs[-1][0], v):
            runs[-1][2] = i
        else:
            runs.append([v, i, i])
    # A one-page head between two that agree is a misread.
    merged: list[list] = []
    for k, r in enumerate(runs):
        if (r[1] == r[2] and merged and k + 1 < len(runs)
                and _same_head(merged[-1][0], runs[k + 1][0])):
            continue
        if merged and _same_head(merged[-1][0], r[0]):
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    merged = [r for r in merged if not _NOT_A_CHAPTER_NAME.match(r[0].strip())]
    stats["runs"] = len(merged)
    if len(merged) < 3:
        stats["refused"] = "fewer than three chapters"
        return [], stats
    stats["mean_run"] = round(stats["with_head"] / len(merged), 2)
    if stats["mean_run"] < CHAPTER_RUN_MIN_MEAN:
        stats["refused"] = (f"heads change every {stats['mean_run']} pages — "
                            f"marginalia, not chapters")
        return [], stats
    # One head owning most of the book is the constant stream, missed.
    widest = max(b - a + 1 for _, a, b in merged)
    if widest > 0.6 * n:
        stats["refused"] = (f"one head spans {widest} of {n} pages — the "
                            f"book's own title, not a chapter")
        return [], stats
    # Mostly one-page runs are repeating section names, not chapters.
    if sum(1 for _, a, b in merged if b - a + 1 >= 3) < 3:
        stats["refused"] = "fewer than three chapters span three pages"
        return [], stats
    # A chapter's opening page prints no running head, so step back onto it
    # where no other chapter has claimed it.
    claimed = {p for _, a, b in merged for p in range(a, b + 1)}
    out = []
    for t, a, b in merged:
        if a - 1 >= 0 and (a - 1) not in claimed:
            a -= 1
        out.append(Chapter(t, a, b))
    return out, stats


# A line of furniture that carries this much is a sentence or a title.
LONE_LINE_CHARS = 60
LONE_LINE_WORDS = 8
# Two lines this alike are one running head, varied.
LONE_ALIKE = 0.8


def _full_line(text: str) -> bool:
    return len(text) > LONE_LINE_CHARS \
        or len(re.findall(r"[A-Za-z]{2,}", text)) > LONE_LINE_WORDS


_HEADING = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.S)


def _titled(key: str) -> str:
    """A head's words without a section number before or a folio after."""
    return re.sub(r"^(?:\d+|[ivxlc]+)[.)]?\s+|\s+\d+$", "", key)


def restore_lone_furniture(pages: "list[Page]", bodies: "list[str]"
                           ) -> "list[tuple[int, str]]":
    """
    Put back into its page a full line the layout called furniture that the
    book never repeats (a caption, a source note, an imprint), and say which.

    A line matching a heading anywhere in the book stays out: it is a short
    article's running head shown once. Nothing is put back on an otherwise
    empty page: that would add a page and shift every later page's index,
    which the reviewer's decisions are keyed by.

    A foot goes back at the end of the page, a head at the start.
    """
    restored: "list[tuple[int, str]]" = []
    if not all(p.furniture_known for p in pages):
        # a page cached before furniture was kept would hide the repetition
        return restored
    texts = [[" ".join(_strip_tags(b.html).split()) for b in p.furniture
              if b.html] for p in pages]
    headings = [_titled(_head_key(_strip_tags(h)))
                for body in bodies for h in _HEADING.findall(body)]
    for i, page in enumerate(pages):
        if i >= len(bodies):
            break
        if "<img" not in bodies[i] and not re.search(
                r"\w", _strip_tags(bodies[i])):
            continue
        keep = []
        for b in page.furniture:
            t = " ".join(_strip_tags(b.html or "").split())
            if not t or not _full_line(t) or parse_folio(t) is not None:
                keep.append(b)
                continue
            key = _head_key(t)
            elsewhere = any(
                difflib.SequenceMatcher(None, key, _head_key(u)).ratio()
                >= LONE_ALIKE
                for j, us in enumerate(texts) if j != i for u in us)
            titled = _titled(key)
            if elsewhere or any(
                    difflib.SequenceMatcher(None, titled, h).ratio()
                    >= LONE_ALIKE for h in headings):
                keep.append(b)
                continue
            at_top = b.label == "PageHeader" or (
                b.label != "PageFooter" and b.box is not None
                and (b.box[1] + b.box[3]) / 2 < 0.5)
            bodies[i] = b.html + bodies[i] if at_top else bodies[i] + b.html
            restored.append((i, t))
        page.furniture = keep
    return restored


TITLE_HEAD_BAND = 0.09      # a block ending this near the top of its page
TITLE_HEAD_SIGHTINGS = 2     # pages besides its own that print it as furniture

# Block width per character, as a share of page width: a running head is set
# small, a title page's title large.
TITLE_HEAD_MAX_CHAR = 0.025


def _letters(text: str) -> str:
    return " ".join(re.sub(r"[^a-z]+", " ", text.translate(_SETTING).casefold()).split())


def strip_title_heads(pages: "list[Page]", bodies: "list[str]", title: str
                      ) -> "list[tuple[int, str]]":
    """
    Take out of the body a running head that is the book's own title, where
    the layout called it a heading: (page, text) for each taken.

    Found by position (the top band), since the reading order can put it
    mid-page. Only the title is taken (it never opens a chapter), only where
    other pages print it as furniture, and never where it is all the page holds.
    """
    taken: "list[tuple[int, str]]" = []
    names = {_letters(title), _letters(title.split(":")[0])} - {""}
    if not names:
        return taken
    seen: "dict[str, set]" = {}
    for i, p in enumerate(pages):
        for b in p.furniture:
            seen.setdefault(_letters(_strip_tags(b.html or "")), set()).add(i)
    for i, page in enumerate(pages):
        if i >= len(bodies):
            break
        for b in list(page.blocks):
            if b.box is None or b.box[3] > TITLE_HEAD_BAND \
                    or b.label not in ("SectionHeader", "Text"):
                continue
            text = " ".join(_strip_tags(b.html).split())
            key = _letters(text)
            if key not in names or len(seen.get(key, set()) - {i}) < TITLE_HEAD_SIGHTINGS:
                continue
            if not any(o is not b and (o.kind == "figure" or _letters(_strip_tags(o.html)))
                       for o in page.blocks):
                continue
            if (b.box[2] - b.box[0]) / max(len(text), 1) > TITLE_HEAD_MAX_CHAR:
                continue                # the title, set as a title page sets it
            page.blocks.remove(b)
            bodies[i] = page.render()
            taken.append((i, text))
    return taken


def furniture_texts(pages: "list[Page]") -> "list[list[str]]":
    """The text of each page's running heads and feet, as the folio audit and
    the chapter reading take it."""
    return [[_strip_tags(b.html) for b in p.furniture if b.html] for p in pages]
