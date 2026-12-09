"""The book's contents: the printed contents parsed and placed, chapter
openings found and set at one rank, running-head chapters merged in where
the contents missed them, and layout-labelled headings as a fallback.
"""
from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING, NamedTuple

from .folios import ROMAN_FOLIO_BASE
from .furniture import _same_head
from .markup import _roman_to_int, _strip_tags
from .model import Page

if TYPE_CHECKING:
    from .folios import Folio
    from .furniture import Chapter


def labelled_heads(pages: "list[Page]") -> "list[tuple[int, int, str]]":
    """Every heading the layout labelled (SectionHeader): the page it stands
    on, its rank from its <hN>, and its text, cut at ninety characters. A
    bare number is a note marker the layout took for a heading, and is left
    out."""
    out = []
    for p in pages:
        for b in p.blocks:
            if b.label != "SectionHeader" or not b.html:
                continue
            t = re.sub(r"\s+", " ", _strip_tags(b.html)).strip()
            rank = re.match(r"\s*<h([1-6])", b.html)
            if t and not re.fullmatch(r"\d{1,3}", t):
                out.append((p.index, int(rank.group(1)) if rank else 3, t[:90]))
    return out


def labelled_contents_pages(pages: "list[Page]") -> "set[int]":
    """The pages on which the layout labelled a printed contents."""
    return {p.index for p in pages for b in p.blocks if b.label == "TableOfContents"}


# A division's designation ("Chapter 1", "PART ONE", "III."), stripped from
# both sides before titles are compared. Four digits are a title ("1984").
_DESIGNATION = r"(?:chapter|part|section|book|appendix)"


# A spelled-out number, read only after a designation ("One Hundred Years"
# is a title). Longest spelling first and a boundary at the end, or
# "FOURTEEN" matches "four".
_NUMBER_WORD = (
    r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    r"|ten|eleven|twelve"
    r"|one|two|three|four|five|six|seven|eight|nine)\b")


_CHAPTER_MARK = re.compile(
    r"^\s*(?:"
    rf"{_DESIGNATION}\s+{_NUMBER_WORD}"
    rf"|{_DESIGNATION}?\s*(?:\d{{1,3}}|[ivxlc]{{1,7}})"
    r")\s*[:.\-—]?\s+", re.I)


def _bare_title(t: str) -> str:
    """A division's title with its designation taken off."""
    return " ".join(_CHAPTER_MARK.sub("", t).split())


def _names_chapter(heading: str, head: str) -> bool:
    """Whether a heading on the page is the chapter this running head names.

    A running head may drop the subtitle, cut at punctuation ("INTRODUCTION"
    for "Introduction: Going Inside"); a cut at a plain space is refused.
    """
    a = " ".join(heading.lower().split())
    b = " ".join(head.lower().split())
    if _same_head(a, b):
        return True
    # Contents lines and opening pages often disagree about carrying the
    # chapter's number: compare with the designation stripped from both.
    ba, bb = _bare_title(a), _bare_title(b)
    if ba and bb and _same_head(ba, bb):
        return True
    a, b = ba or a, bb or b
    if len(b) < 6 or len(a) < 6:
        return False
    lo, hi = (b, a) if len(b) <= len(a) else (a, b)
    if hi.startswith(lo) and hi[len(lo):len(lo) + 1] in (":", ".", ",",
                                                         "—", "–", "-"):
        return True
    # The mirror image: a head that is the subtitle, cut at punctuation.
    rest = hi[:len(hi) - len(lo)].rstrip()
    return hi.endswith(lo) and bool(rest) and rest[-1] in (":", ".", ",",
                                                           "—", "–", "-")


def promote_chapter_headings(bodies: list[str],
                             chapters: "list[Chapter]") -> int:
    """Put each chapter's own title at the top of the document outline.

    h1 is often the title page while chapters sit at h2 or h3, and reading
    systems build the outline from these tags. Only a heading naming the
    chapter, near where it opens, is promoted; nothing is demoted.
    """
    n = 0
    floor = 0
    for c in chapters:
        # The head names a chapter from the page after its opening, which on
        # a verso-title book can be two leaves back. Never search past the
        # previous chapter's end.
        window = [p for p in range(c.start - 2, c.start + 2)
                  if floor <= p < len(bodies)]
        floor = c.end + 1
        for pi in window:
            if not 0 <= pi < len(bodies):
                continue
            hit = False
            for m in re.finditer(r"<h([1-6])([^>]*)>(.*?)</h\1>",
                                 bodies[pi], re.S):
                rank, attrs, inner = m.group(1), m.group(2), m.group(3)
                text = " ".join(_strip_tags(inner).split())
                if rank == "1" or not _names_chapter(text, c.title):
                    continue
                bodies[pi] = (bodies[pi][:m.start()]
                              + f"<h1{attrs}>{inner}</h1>"
                              + bodies[pi][m.end():])
                n += 1
                hit = True
                break
            if hit:
                break
    return n


# A contents line naming front or back matter, which belongs to no chapter.
_APPARATUS_WORD = re.compile(
    r"\b(notes?|references?|index|bibliography|works cited|"
    r"acknowledge?ments?|preface|foreword|afterword|"
    r"glossary|chronolog(?:y|ies)|appendix|appendices|abbreviations|contributors|"
    r"further reading|about the author|credits|permissions)\b", re.I)


def APPARATUS_ROW(title: str):
    """Whether a contents line names the book's apparatus rather than a
    part of its argument.

    The word may fall anywhere in a line of three words or fewer
    ("PERSONAL ACKNOWLEDGMENTS"); longer lines would claim real sections.
    """
    t = " ".join((title or "").split())
    return _APPARATUS_WORD.match(t) or (
        _APPARATUS_WORD.search(t) if len(t.split()) <= 3 else None)


# What a contents row can name that is not a division of the book: a
# caption set like a chapter title would otherwise rank as a chapter.
NOT_A_DIVISION = re.compile(
    r"\s*(exhibit|figure|fig\.|table|plate|map|chart|diagram|box|"
    r"illustration|appendix table)\b", re.I)


PART_HEAD = re.compile(
    r"\s*(BOOK|PART|VOLUME|SECTION|APPENDI(X|CES))\b", re.I)


class TocEntry(NamedTuple):
    """One line of a book's own table of contents, as printed."""
    title: str
    folio: int | None        # None: an unnumbered line. Roman is carried
                             # as i - ROMAN_FOLIO_BASE, as the audit carries it
    folio_text: str          # the number as printed, roman numerals included
    depth: int               # 0 = top grouping, 1 = subgroup, 2 = leaf
    # How the page set this line: bold for a chapter, indent for its members.
    bold: bool = False
    indent: int = 0
    src_page: int = -1


# A contents line that is nothing but the designation — the book puts
# "CHAPTER ONE" on one line and names the chapter on the next.
_DESIGNATION_ONLY = re.compile(
    rf"^\s*{_DESIGNATION}\s+(?:\d{{1,3}}|[ivxlcdm]+|{_NUMBER_WORD})"
    r"\s*[.:—–-]?\s*$", re.I)


# A line carrying no title at all: a folio, roman or arabic, or the date
# range that finishes the title above it.
_FOLIO_ONLY = re.compile(r"^\s*(?:[ivxlcdm]+|[\d\s.,:–—-]+)\s*$", re.I)


def _line_text(el) -> str:
    """An element's text with its line breaks kept as spaces
    (text_content() closes up a <br/>)."""
    for br in el.iter("br"):
        br.tail = " " + (br.tail or "")
    return " ".join((el.text_content() or "").split())


def _fold_contents_lines(lines: "list[str]") -> "list[str]":
    """Put a designation back together with the title it introduces.

    Also joins a title broken across lines, where the first part ends in a
    comma or colon.
    """
    out: "list[str]" = []
    for line in lines:
        starts_one = bool(_DESIGNATION_ONLY.match(line))
        folio = bool(_FOLIO_ONLY.match(line))
        unfinished = bool(out) and out[-1].rstrip().endswith((",", ":"))
        if out and _DESIGNATION_ONLY.match(out[-1]) and not starts_one \
                and not folio:
            sep = "" if out[-1].rstrip().endswith((":", ".", "-", "—", "–")) else "."
            out[-1] = f"{out[-1].rstrip()}{sep} {line}"
        elif out and unfinished and not starts_one:
            # A comma or colon ending a contents line says the title goes on;
            # this is also what keeps a year range with its title.
            out[-1] = f"{out[-1].rstrip()} {line}"
        elif folio:
            continue                 # a page number, standing on its own
        else:
            out.append(line)
    return out


# A page calls itself a contents page, as against using the word: a label
# stands alone, a common noun takes an article ("the contents").
_NAMES_ITSELF_CONTENTS = re.compile(
    r"(?<!\bthe )(?<!\bits )(?<!\btheir )(?<!\bthis )(?<!\bwhose )contents\b")


# The table's own column headings. They sit in a row like any other and,
# where the leading cell is blank, look exactly like a subordinate entry.
_COLUMN_HEADING = re.compile(
    r"^(?:page|pages|contents|chapter|section|paragraphs?|title|no\.?)$", re.I)


def _blank_lead_runs(body: str) -> bool:
    """Whether this page's blank-leading-cell rows ever come two in a row.

    Subsections and chapter bylines are both set with the number cell
    empty; subsections come in runs, a byline is one line per chapter.
    """
    run = 0
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S):
        cells = re.findall(r"<td[^>]*/>|<td[^>]*>(.*?)</td>", row, re.S)
        vals = [" ".join(re.sub(r"<[^>]+>", "", c or "").split()) for c in cells]
        if len(vals) >= 2 and not vals[0] and vals[1]:
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def _leads_indented_rows(el, indent: int, need: int = 2) -> bool:
    """Whether the contents rows after this one are set further in than it.

    A grouping has its members set under it; two are required, so one
    indented straggler cannot promote a line.
    """
    deeper = 0
    for sib in el.itersiblings("tr"):
        raw = [td.text_content() or "" for td in sib.iter("td", "th")]
        cells = [" ".join(r.split()) for r in raw]
        if not any(cells):
            continue
        if next((len(r) - len(r.lstrip())
                 for r, c in zip(raw, cells) if c), 0) <= indent:
            return False
        deeper += 1
        if deeper >= need:
            return True
    return False


def _peer_banners(el, word: str) -> bool:
    """Whether the page prints other folio-less lines of the same designation.

    A series (Part I, Part II, ...) marks banners where indentation does not.
    """
    for sib in (list(el.itersiblings("tr", preceding=True))
                + list(el.itersiblings("tr"))):
        cells = [c for c in (" ".join((td.text_content() or "").split())
                             for td in sib.iter("td", "th")) if c]
        if len(cells) != 1:
            continue
        m = PART_HEAD.match(cells[0])
        if m and m.group(1).lower() == word:
            return True
    return False


def parse_printed_toc(bodies: list[str], limit: int = 25,
                      book_title: "str | None" = None
                      ) -> tuple[list[TocEntry], set[int]]:
    """
    The book's own contents pages, read back as structure.

    The layout renders a printed contents as a table (one row per line,
    folio in its own cell, groups as headings), so this is a parse. A page
    qualifies if it says so, if it has dot leaders, or if it continues a
    contents page and still looks like one.
    """
    try:
        from lxml import html as lhtml
    except ImportError:
        return [], set()
    entries: list[TocEntry] = []
    toc_pages: set[int] = set()
    prev_was_toc = False
    for page_i, body in enumerate(bodies[:limit]):
        text_open = _strip_tags(body)[:1000].lower()
        rows_here = body.count("</tr>")
        # A contents page need not say "contents": dot leaders mark one.
        leaders = len(re.findall(r"[.·…]\s*[.·…]\s*[.·…]", body))
        # Rows or list items: the layout renders a block it has labelled a
        # contents as <li> items rather than a table.
        lines_here = rows_here + body.count("</li>")
        looks_like_contents = lines_here >= 5 and leaders >= max(3, lines_here // 3)
        # A bare list of titles runs on to the next page as paragraphs.
        short_lines = len([m for m in re.finditer(r"<p>([^<]{3,120})</p>", body)
                           if re.search(r"[A-Za-z]{3}", m.group(1))])
        is_toc = (bool(_NAMES_ITSELF_CONTENTS.search(text_open))
                  or looks_like_contents
                  or (prev_was_toc and (rows_here >= 5 or short_lines >= 5)))
        prev_was_toc = is_toc
        if not is_toc:
            continue
        toc_pages.add(page_i)
        try:
            root = lhtml.fragment_fromstring(body, create_parent="div")
        except Exception:
            continue
        subordinate_runs = _blank_lead_runs(body)
        # A contents page with no table: titles usually without folios,
        # placed later by hunting the title through the book.
        if not body.count("</tr>"):
            # Headings and list items as well as paragraphs; nothing here is
            # ranked. A line ending in a dot leader and folio is a full entry.
            pending: list = []

            def flush():
                for t in _fold_contents_lines(pending):
                    entries.append(TocEntry(t, None, "", 2))
                pending.clear()

            for el in root.iter("p", "h1", "h2", "h3", "h4", "li"):
                raw_t = " ".join(_line_text(el).split())
                led = re.match(r"^(.*?\S)\s*[.·…]{2,}[\s.·…]*(\d{1,3}|[ivxlcdm]{1,7})$",
                               raw_t, re.I)
                t = re.sub(r"[\s.·…]+$", "", raw_t)
                # A lone folio is carried as far as the fold: it may finish a
                # title broken before its year range.
                if not (t and len(t) <= 120):
                    continue
                if led and re.search(r"[A-Za-z]{3}", led.group(1)) \
                        and "contents" not in led.group(1).lower():
                    flush()
                    title = re.sub(r"[\s.·…]+$", "", led.group(1))
                    folio_text = led.group(2)
                    folio = _contents_folio(folio_text)
                    entries.append(TocEntry(title, folio, folio_text, 2, False, 0, page_i))
                    continue
                if not _FOLIO_ONLY.match(t) and not (
                        3 <= len(t) and re.search(r"[A-Za-z]{3}", t)):
                    continue
                if "contents" in t.lower():
                    continue
                if book_title and _same_head(t, book_title):
                    continue
                pending.append(t)
            flush()
            continue
        for el in root.iter():
            if el.tag in ("h1", "h2", "h3", "h4"):
                t = " ".join((el.text_content() or "").split())
                # A heading here is a part division, unless it is the book's
                # own title reprinted on a continuation page.
                if t and "contents" not in t.lower() \
                        and not (book_title and _same_head(t, book_title)):
                    entries.append(TocEntry(t, None, "", 0 if el.tag in ("h1", "h2", "h3") else 1))
            elif el.tag == "tr":
                tds = list(el.iter("td", "th"))
                # Keep <br/> as a space (text_content() closes it up); the
                # tail carries it so the leading indent is left alone.
                for br in el.iter("br"):
                    br.tail = " " + (br.tail or "")
                raw = [td.text_content() or "" for td in tds]
                cells = [" ".join(r.split()) for r in raw]
                # the title is every cell but the folio; its own typography
                # is the book's statement about rank
                bold = any(len(td.findall(".//b")) or len(td.findall(".//strong"))
                           for td in tds[:-1] or tds)
                indent = next((len(r) - len(r.lstrip())
                               for r, c in zip(raw, cells) if c), 0)
                cells = [c for c in cells if c]
                if not cells:
                    continue
                folio_text = cells[-1]
                title = " ".join(cells[:-1]) if len(cells) > 1 else ""
                # printed dot leaders survive OCR as trailing runs of dots
                title = re.sub(r"[\s.·…]+$", "", title)
                m = re.fullmatch(r"(\d{1,3})", folio_text)
                cm = re.fullmatch(r"(\d{1,2})-(\d{1,3})", folio_text)
                # "A-12" encodes as folios_from_furniture encodes it.
                lm = re.fullmatch(r"([A-Z])-([1-9]\d{0,2})", folio_text)
                roman = re.fullmatch(r"[ivxlc]+", folio_text.lower())
                if lm and title:
                    entries.append(TocEntry(
                        title,
                        (100 + ord(lm.group(1)) - ord("A")) * 1000
                        + int(lm.group(2)), folio_text, 2, bold, indent, page_i))
                elif cm and title:
                    entries.append(TocEntry(title, int(cm.group(1)) * 1000
                                            + int(cm.group(2)), folio_text, 2,
                                            bold, indent, page_i))
                elif m and title:
                    entries.append(TocEntry(title, int(m.group(1)), folio_text,
                                            2, bold, indent, page_i))
                elif roman and title:
                    entries.append(TocEntry(title, _contents_folio(folio_text),
                                            folio_text, 2, bold, indent, page_i))
                else:
                    # A folio-less row may be a part banner: kept if short, if
                    # the rows below are indented under it, or if it has peers.
                    # A chapter whose number has a cell of its own and no
                    # folio is rejoined into one entry.
                    if (len(cells) == 2
                            and re.fullmatch(r"\d{1,3}|[ivxlcdm]{1,7}",
                                             cells[0], re.I)
                            and re.search(r"[A-Za-z]{3}", cells[1])):
                        entries.append(TocEntry(f"{cells[0]} {cells[1]}", None,
                                                "", 2, bold, indent, page_i))
                        continue
                    full = re.sub(r"[\s.·…]+$", "", " ".join(cells))
                    words = len(full.split())
                    mark = PART_HEAD.match(full)
                    if mark and words >= 2 and (
                            words <= 8
                            or _leads_indented_rows(el, indent)
                            or _peer_banners(el, mark.group(1).lower())):
                        entries.append(TocEntry(full, None, "", 0))
                    elif (len(cells) == 1 and len(raw) >= 2
                            and subordinate_runs
                            and not raw[0].strip()
                            and 3 <= len(full) <= 120
                            and re.search(r"[A-Za-z]{3}", full)
                            and not _FOLIO_ONLY.match(full)
                            and not _COLUMN_HEADING.match(full)):
                        # A folio-less subsection: the empty leading cell is
                        # the whole guard (column headings and stray lines
                        # lack it).
                        entries.append(TocEntry(full, None, "", 2, bold,
                                                indent, page_i))
    # Prefixed subsections ((1)…(6)) outrank typography. Indentation is
    # measured per page, from rows only (headings carry no indent).
    by_page: dict = {}
    for e in entries:
        if e.depth == 2:
            by_page.setdefault(e.src_page, []).append(e.indent)
    # The floor is the shallowest indent several rows share; a lone
    # flush-left row (the book's own name) is an outlier.
    from collections import Counter as _C
    floor = {}
    for pg, v in by_page.items():
        tally = _C(v)
        real = [ind for ind, n in tally.items() if n >= 2]
        floor[pg] = min(real) if real else min(v)
    entries = [e._replace(indent=e.indent - floor.get(e.src_page, 0))
               for e in entries]

    ranked = _lift_trailing_apparatus(_infer_row_depths(entries))
    if ranked == entries:            # the prefix rule found nothing to read
        ranked = _lift_trailing_apparatus(_depths_from_typography(ranked))
    return _close_group_on_outdent(ranked), toc_pages


def _close_group_on_outdent(entries: "list[TocEntry]") -> "list[TocEntry]":
    """End a part when the contents stops setting lines inside it.

    A line cannot belong to a group whose members are set further in than it.
    """
    out = list(entries)
    open_group = False
    inside = None                # how far in this group's members are set
    for i, e in enumerate(entries):
        if e.depth == 0:
            open_group, inside = True, None
            continue
        if not open_group:
            continue
        if inside is None:
            inside = e.indent
        elif e.indent < inside:
            out[i] = e._replace(depth=0)
            inside = None
    return out


def _lift_trailing_apparatus(entries: "list[TocEntry]") -> "list[TocEntry]":
    """The book's back matter belongs to the book, not to its last chapter.

    Only the apparatus run at the very end of the contents is lifted to the
    top level; a References line between chapters stays its chapter's.
    """
    # Only where there is a hierarchy to be buried in.
    if not any(e.depth < 2 for e in entries):
        return entries
    # Lift to the book's top rank: at depth 1, parts at 0 would swallow it.
    top = min(e.depth for e in entries)
    out = list(entries)
    for i in range(len(out) - 1, -1, -1):
        if out[i].depth != 2 or not APPARATUS_ROW(out[i].title):
            break
        out[i] = out[i]._replace(depth=top)
    return out


def _infer_row_depths(entries: "list[TocEntry]") -> "list[TocEntry]":
    """Read the hierarchy declared by parenthesized prefixes ((1), (a)).

    Believed only when at least three rows carry one. A row is promoted
    only when a subsection follows it, so no grouping is empty."""
    sub = re.compile(r"^\([0-9a-z]{1,3}\)\s")
    rows = [i for i, e in enumerate(entries) if e.depth == 2]
    n_sub = sum(1 for i in rows if sub.match(entries[i].title))
    if n_sub < 3 or n_sub == len(rows):
        return entries
    out = list(entries)
    for k, i in enumerate(rows):
        if sub.match(entries[i].title):
            continue
        nxt = rows[k + 1] if k + 1 < len(rows) else None
        if nxt is None or not sub.match(entries[nxt].title):
            continue
        # The subsection must follow this chapter: a shallower heading in
        # between means the (1) belongs to another group.
        if any(e.depth < 2 for e in entries[i + 1:nxt]):
            continue
        if NOT_A_DIVISION.match(entries[i].title):
            continue
        out[i] = entries[i]._replace(depth=1)
    return out


def _depths_from_typography(entries: "list[TocEntry]") -> "list[TocEntry]":
    """The other way a contents page declares its hierarchy: bold chapters,
    indented members.

    Bold leads (indentation can be lost on a second page); indentation is
    read only where nothing is bold. At least three of each kind are
    needed, so a uniform contents stays flat.
    """
    rows = [i for i, e in enumerate(entries) if e.depth == 2]
    if len(rows) < 6:
        return entries
    heads = [i for i in rows if entries[i].bold]
    if len(heads) < 3 or len(heads) == len(rows):
        # Nothing bold, or everything: use indentation. The baseline is the
        # shallowest indent at least three rows share; a lone flush-left row
        # and the commonest indent would both mislead.
        from collections import Counter
        tally = Counter(entries[i].indent for i in rows)
        levels = [ind for ind, n in tally.items() if n >= 3]
        if not levels:
            return entries
        base = min(levels)
        heads = [i for i in rows if entries[i].indent == base]
        if len(heads) < 3 or len(heads) == len(rows):
            return entries
        subs = {i for i in rows if i not in heads}
    else:
        subs = {i for i in rows if not entries[i].bold}
    # The apparatus is not a subsection, or the last chapter adopts it.
    subs = {i for i in subs if not APPARATUS_ROW(entries[i].title)}
    if len(subs) < 3:
        return entries
    # Every row at the head level is a head, whether or not anything
    # follows it: rank belongs to the level.
    out = list(entries)
    for i in rows:
        if i not in heads or NOT_A_DIVISION.match(entries[i].title):
            continue
        out[i] = entries[i]._replace(depth=1)
    return out


def _contents_folio(text: str) -> "int | None":
    """A contents line's printed folio, in the encoding the folio audit uses.

    Roman included: without an address, front matter falls to the title
    hunt, which only moves forward.
    """
    t = text.strip()
    if t.isdigit():
        # Three digits at most, as in parse_folio: a year is not a page.
        return int(t) if 1 <= len(t) <= 3 and int(t) else None
    if re.fullmatch(r"[ivxlc]+", t, re.I):
        r = _roman_to_int(t)
        if r is not None:
            return r - ROMAN_FOLIO_BASE
    return None


def _folio_series(n: int) -> int:
    """Which numbering a folio belongs to: Roman front matter, plain Arabic,
    or a compound form. The resolver never interpolates across two."""
    return -1 if n < 0 else n // 1000


def folio_resolver(folios: "list[Folio]") -> "callable":
    """
    Printed folio → position in the book, exact where read, pinned where not.

    An unread folio is placed by its distance from the nearest anchor on
    each side, and both sides must agree.
    """
    by_series: dict = {}
    for f in folios:
        if f.confident and f.number is not None:
            by_series.setdefault(_folio_series(f.number), []).append(
                (f.number, f.index))
    for v in by_series.values():
        v.sort()

    def resolve(folio: int) -> int | None:
        anchors = by_series.get(_folio_series(folio), [])
        if not anchors:
            return None
        import bisect
        i = bisect.bisect_left(anchors, (folio, -1))
        if i < len(anchors) and anchors[i][0] == folio:
            return anchors[i][1]
        left = anchors[i - 1] if i > 0 else None
        right = anchors[i] if i < len(anchors) else None
        cand_l = left[1] + (folio - left[0]) if left else None
        cand_r = right[1] - (right[0] - folio) if right else None
        if cand_l is not None and cand_r is not None:
            return cand_l if cand_l == cand_r else None   # neighbours disagree: refuse
        return cand_l if cand_l is not None else cand_r

    return resolve


def _title_on_page(title: str, text: str) -> bool:
    """Whether enough of a contents line's words appear in a page's text."""
    words = [w for w in re.findall(r"[a-z0-9']+", title.lower()) if len(w) > 2]
    if not words:
        return False
    hay = text.lower()
    hits = sum(1 for w in words if w in hay)
    # Three fifths, rounded up (a two-word title needs both words).
    need = -(-len(words) * 3 // 5)
    return hits >= max(1, need)


def _title_names_this_page(title: str, text: str) -> bool:
    """
    A stricter title test, for lines with no folio to corroborate them.
    """
    # A chapter prints its title whole: a contiguous phrase is not supplied
    # by prose on the same subject.
    flat = lambda t: " " + re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() + " "
    hay = flat(text)
    needle = flat(title)
    if len(needle) > 6 and needle in hay:
        return True
    # The opening page may omit the number the contents carries.
    bare = re.sub(r"^\s*(?:[0-9]{1,3}|[ivxlcIVXLC]{1,5})[\s.:)-]+", "", title)
    if bare != title:
        needle = flat(bare)
        # Without its numeral the title alone matches a half-title page, so
        # the page must also go on to talk.
        if len(needle) > 6 and needle in hay and len(text.split()) >= 40:
            return True
    return False


def _place_toc_entries(bodies: list[str], folios,
                       dropped: "set[int]" = frozenset(),
                       book_title: "str | None" = None):
    """Resolve each printed-contents line to a page, refusing placements that
    break the contents' own order.

    A chapter number read as a folio can pull another line onto the wrong
    page, and title checks miss it. Placed pages must ascend in contents
    order; placements off the long ascending runs are refused.
    """
    printed, toc_pages = parse_printed_toc(bodies, book_title=book_title)
    resolve = folio_resolver(folios)
    placed: list[tuple] = []          # (entry, target | None, verified)
    for e in printed:
        # Groupings without a folio have nothing to resolve.
        if e.folio is None and e.depth < 2:
            placed.append((e, None, False))
            continue
        target = resolve(e.folio) if e.folio is not None else None
        verified = False
        if target is not None:
            # a contents line may point a page or two off after drops and
            # unread folios; the title's own words settle it
            cands = [t for t in (target, target + 1, target - 1)
                     if 0 <= t < len(bodies) and t not in dropped]
            hit = next((t for t in cands
                        if _title_on_page(e.title, _strip_tags(bodies[t]))),
                       None)
            if hit is not None:
                target, verified = hit, True
        placed.append((e, target, verified))
    leaf = [(k, t) for k, (e, t, _) in enumerate(placed) if t is not None]

    def lis(seq):
        n = len(seq)
        best, prev = [1] * n, [-1] * n
        for i in range(n):
            for j in range(i):
                if seq[j][1] <= seq[i][1] and best[j] + 1 > best[i]:
                    best[i], prev[i] = best[j] + 1, j
        i = max(range(n), key=lambda k: best[k])
        out = set()
        while i != -1:
            out.add(seq[i][0])
            i = prev[i]
        return out

    if len(leaf) >= 3:
        # A contents may hold several ascending lists (chapters, then
        # figures). The longest run is kept, further runs only if long
        # enough to be a real list; the residue (spikes) is refused.
        keep: set = lis(leaf)
        remaining = [x for x in leaf if x[0] not in keep]
        while len(remaining) >= 5:
            run = lis(remaining)
            if len(run) < 5:
                break
            keep |= run
            remaining = [x for x in remaining if x[0] not in run]
        for k, t in leaf:
            if k not in keep:
                e, _, _ = placed[k]
                placed[k] = (e, None, False)
    return placed, toc_pages


# A bold numbered block standing alone (fragment start or after a block
# close); bold inside running text is emphasis.
BOLD_HEAD_BLOCK = re.compile(
    r"(^|</(?:p|h\d|ol|ul|table|figure)>)(\s*)<b>\s*(\d{1,2})\.\s+([^<]+?)\s*</b>")


# A chapter-opening heading: the word, then a number (arabic, Roman or
# spelled out). The number must end at a boundary ("Chapter Introduction"
# is not chapter I).
CHAPTER_HEAD = re.compile(
    r"<(h[1-6])[^>]*>\s*(?:<[^/][^>]*>\s*)*"
    rf"(CHAPTER|Chapter)\s+(\d{{1,3}}|[IVXL]{{1,7}}|(?i:{_NUMBER_WORD}))"
    r"(?!\w)\s*[.:—-]?\s*(.*?)</\1>", re.S)


_WORD_VALUE = {w: v for v, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split(), start=1)}


_WORD_VALUE.update({w: v for v, w in zip(
    range(20, 100, 10),
    "twenty thirty forty fifty sixty seventy eighty ninety".split())})


def _chapter_head_number(token: str) -> "int | None":
    if token.isdigit():
        return int(token)
    parts = [p for p in re.split(r"[-\s]+", token.lower()) if p]
    if parts and all(p in _WORD_VALUE for p in parts):
        return sum(_WORD_VALUE[p] for p in parts)
    return _roman_to_int(token)


def normalize_chapter_heads(bodies: list[str]) -> int:
    """
    Give every chapter opening the same rank, and its title back.

    Rank is the shallowest level the book used for any chapter. A number
    alone in a heading takes its title from the next heading. Only
    exactly-numbered headings are touched.
    """
    found = []                                   # (page, match, level)
    for i, body in enumerate(bodies):
        for m in CHAPTER_HEAD.finditer(body):
            if _chapter_head_number(m.group(3)) is None:
                continue
            found.append((i, m, int(m.group(1)[1])))
    if len(found) < 2:
        return 0
    rank = min(level for _, _, level in found)
    changed = 0
    for i in sorted({p for p, _, _ in found}, reverse=True):
        body = bodies[i]
        edits = []
        for m in CHAPTER_HEAD.finditer(body):
            if _chapter_head_number(m.group(3)) is None:
                continue
            word, num = m.group(2), m.group(3)
            title = re.sub(r"\s+", " ", _strip_tags(m.group(4))).strip()
            end = m.end()
            if not title:
                # the title is the next heading along, if that is what it is:
                # adjacent, no deeper than a title should be, and short enough
                # to be one rather than a paragraph that got promoted
                nxt = re.match(r"\s*<(h[1-6])[^>]*>(.*?)</\1>", body[m.end():], re.S)
                if nxt and int(nxt.group(1)[1]) >= rank:
                    cand = re.sub(r"\s+", " ", _strip_tags(nxt.group(2))).strip()
                    if 0 < len(cand) <= 90 and not re.match(
                            r"^(CHAPTER|Chapter)\s", cand):
                        title, end = cand, m.end() + nxt.end()
            label = f"{word} {num}" + (f". {title}" if title else "")
            new = f"<h{rank}>{html.escape(label)}</h{rank}>"
            if body[m.start():end] != new:
                edits.append((m.start(), end, new))
        for a, z, new in sorted(edits, reverse=True):
            body = body[:a] + new + body[z:]
            changed += 1
        bodies[i] = body
    return changed


def furniture_absent_from_contents(placed, furn_chapters, pos_of):
    """The chapters the running heads describe that the contents never gave
    the reader: no placed entry lands on the chapter's opening pages, and no
    entry's title names it (even an entry that failed to place).
    """
    targets = {t for _, t, _ in placed if t is not None}
    # Expects the resolved placements (after the title hunt). Only entries
    # the reader gets count as cover: resolved leaves, and groupings.
    emitted = [e for e, t, _ in placed if t is not None or e.depth < 2]

    def covered(c):
        # The same verso window as promote_chapter_headings.
        if any(abs(t - c.start) <= 2 for t in targets):
            return True
        return any(_names_chapter(e.title, c.title)
                   or _names_chapter(c.title, e.title)
                   for e in emitted)

    return [c for c in furn_chapters
            if c.start in pos_of and not covered(c)]


def merge_missing_furniture(placed, missing, furn_total):
    """Give the nav the chapters the margins describe, where the printed
    contents plainly failed to.

    Merged, never replaced: absent chapters are added in page order at
    their running heads' first page. A title without three letters in a
    row is refused.
    """
    depth = min((e.depth for e, _, _ in placed), default=2)
    out = list(placed)
    merged = 0
    # An unresolved entry that names the chapter takes the margins' page
    # rather than gaining a duplicate. The test is looser here (the head may
    # be cut mid-word), in one direction only.
    lent: set = set()
    unresolved = [(k, e) for k, (e, t, _) in enumerate(placed) if t is None]
    for c in sorted(missing, key=lambda c: c.start):
        if not re.search(r"[A-Za-z]{3}", c.title):
            continue
        head_core = re.sub(r"[^a-z]", "", _bare_title(c.title.lower()))
        home = None
        for k, e in unresolved:
            if k in lent:
                continue
            entry_core = re.sub(r"[^a-z]", "", _bare_title(e.title.lower()))
            if (_names_chapter(e.title, c.title)
                    or _names_chapter(c.title, e.title)
                    or (len(head_core) >= 8
                        and entry_core.startswith(head_core))):
                home = k
                lent.add(k)
                break
        if home is not None:
            e, _t, ok = out[home]
            out[home] = (e, c.start, ok)
            merged += 1
            continue
        at = next((k for k, (_, t, _) in enumerate(out)
                   if t is not None and t > c.start), len(out))
        out.insert(at, (TocEntry(c.title, None, "", depth), c.start, False))
        merged += 1
    return out, merged


def contents_confidence(placed, n_pages, missed, furn_unmerged):
    """Warnings for a contents parse that deserves a human eye. Nothing
    downstream reads them."""
    warns = []
    n = len(placed)
    if n and n_pages >= 60 and n * 40 < n_pages:
        warns.append(f"contents parse looks sparse: {n} entr"
                     f"{'y' if n == 1 else 'ies'} for {n_pages} pages")
    if n and missed >= max(3, n // 4):
        warns.append(f"{missed} of {n} contents entries never placed "
                     f"in the book")
    if furn_unmerged >= 3:
        warns.append(f"running heads describe {furn_unmerged} chapter(s) "
                     f"the contents never placed")
    nums = set()
    for e, _, _ in placed:
        t = e.title.strip()
        m = re.match(r"chapter\s+([A-Za-z0-9-]+)", t, re.I)
        v = _chapter_head_number(m.group(1)) if m else None
        if v is None:
            m = re.match(r"(\d{1,3})\b(?!\s*[-\u2013])", t)
            v = int(m.group(1)) if m else None
        if v is not None and v < 200:
            nums.add(v)
    if len(nums) >= 2:
        gaps = sorted(set(range(1, max(nums))) - nums)
        if len(gaps) >= 2:
            shown = ", ".join(map(str, gaps[:6]))
            warns.append(f"chapters {min(nums)}\u2013{max(nums)} are printed "
                         f"but {len(gaps)} number(s) never parsed: {shown}"
                         + (", \u2026" if len(gaps) > 6 else ""))
    return warns


def nav_from_placed(placed, pos_of, kept, bodies, toc_pages,
                    make_link, make_section) -> tuple:
    """The printed contents as a nav tree: links, nested sections, and the
    hunt for folio-less lines. Every id is unique, the title hunt only moves
    forward from the last placement, and an unresolvable grouping becomes a
    bare heading.

    make_link(href, title, uid) / make_section(title, href|None) keep
    ebooklib out of the signature. Returns (links, verified, missed,
    resolved), where resolved is the placed list with every hunt settled."""
    links: list = []
    resolved: list = []
    verified = missed = 0
    next_id = iter(range(10 ** 9))
    empties: list = []
    # Hunt past the contents: a half-title repeats chapter one's words.
    hunt_from = max(toc_pages) if toc_pages else -1
    stack: list = [(-1, links)]
    stripped_cache: dict = {}

    def stripped(t):
        if t not in stripped_cache:
            stripped_cache[t] = _strip_tags(bodies[t])
        return stripped_cache[t]

    for e, target, ok in placed:
        if ok:
            verified += 1
        elif target is not None and target not in pos_of:
            target = None
        if target is None:
            # No folio: hunt the title forward from the last placement, near
            # the top of a page, never on the contents pages.
            search = [t for t in kept if t > hunt_from and t not in toc_pages]
            target = next((t for t in search
                           if _title_names_this_page(
                               e.title, stripped(t)[:300])),
                          None)
            if target is None and hunt_from < 0:
                # Front matter may sit before anything placed; same strict test.
                target = next((t for t in kept[:30] if t not in toc_pages
                               and _title_names_this_page(
                                   e.title, stripped(t)[:400])),
                              None)
        if target is not None and target in pos_of:
            # Every placement moves the hunt forward, folio-resolved included.
            hunt_from = max(hunt_from, target)
        resolved.append((e, target if target in pos_of else None, ok))
        if e.depth < 2:
            # A grouping. One that resolved keeps its link; one that never
            # does is a heading only.
            sect: list = []
            while stack and stack[-1][0] >= e.depth:
                stack.pop()
            href = (f"page_{target:04d}.xhtml"
                    if target is not None and target in pos_of else None)
            head = make_section(e.title, href)
            slot = [(head, sect)]
            stack[-1][1].append(slot)
            # An empty <ol/> is invalid in a nav: a childless grouping is
            # turned back into a link below.
            empties.append((slot, e.title, href))
            stack.append((e.depth, sect))
            continue
        if target is None or target not in pos_of:
            missed += 1
            continue
        # One monotonic counter for every id, so none repeat.
        stack[-1][1].append(make_link(f"page_{target:04d}.xhtml", e.title,
                                      f"toc{next(next_id)}-{pos_of[target]}"))
    # Childless groupings become links again, or vanish if they never
    # resolved to a page — either way no empty <ol> reaches the reader.
    for slot, title, href in empties:
        if slot[0][1]:
            continue
        slot[0] = (("link", make_link(href, title, f"toc{next(next_id)}-g"))
                   if href else None)
    def _flatten(seq):
        out = []
        for item in seq:
            if isinstance(item, list):          # a grouping's slot
                item = item[0]
                if item is None:                # never resolved: drop it
                    continue
                if item[0] == "link":           # pruned to a plain link
                    out.append(item[1])
                else:
                    out.append((item[0], _flatten(item[1])))
            else:
                out.append(item)
        return out
    return _flatten(links), verified, missed, resolved


def promote_missing_chapter_heads(bodies: list[str]) -> int:
    """
    Recover a chapter opening the layout ran into the prose.

    Only a hole is filled: the number must be missing from the sequence,
    lie between its neighbours' pages, open a sentence, and be the only
    such mention there. The title is left in the prose: where it ends
    cannot be known.
    """
    found = []
    for i, body in enumerate(bodies):
        for m in CHAPTER_HEAD.finditer(body):
            no = _chapter_head_number(m.group(3))
            if no is not None:
                found.append((no, i, int(m.group(1)[1])))
    if len(found) < 2:
        return 0                              # nothing to be a gap between
    found.sort()
    rank = min(level for _, _, level in found)
    seen = {no: page for no, page, _ in found}
    pages_in_order = [seen[no] for no in sorted(seen)]
    if any(b < a for a, b in zip(pages_in_order, pages_in_order[1:])):
        return 0                              # sequence disagrees with the book
    filled = 0
    for missing in range(min(seen) + 1, max(seen)):
        if missing in seen:
            continue
        lo, hi = seen.get(missing - 1), seen.get(missing + 1)
        if lo is None or hi is None or hi <= lo:
            continue
        word = "CHAPTER" if any(
            CHAPTER_HEAD.search(bodies[p]) and
            CHAPTER_HEAD.search(bodies[p]).group(2) == "CHAPTER"
            for p in (lo, hi)) else "Chapter"
        pat = re.compile(
            r"(?<=[.!?])(\s+)(" + word + r"\s+" + str(missing) + r")\s+(?=[A-Z])")
        hits = [(p, m) for p in range(lo, hi + 1)
                for m in pat.finditer(bodies[p])]
        if len(hits) != 1:
            continue
        p, m = hits[0]
        body = bodies[p]
        # Split the paragraph: what came before stays in it, the opening
        # becomes a heading of the rank its siblings use, the remainder
        # resumes in a fresh paragraph.
        head = f"</p><h{rank}>{word} {missing}</h{rank}><p>"
        bodies[p] = body[:m.start()] + head + body[m.end():]
        filled += 1
    return filled


def chapter_head_contents(bodies: list[str]) -> "list[tuple[int, str]]":
    """
    (page, label) for each chapter opening, as a contents list of last resort,
    used only when no printed contents parsed.
    """
    out, seen = [], set()
    for i, body in enumerate(bodies):
        for m in CHAPTER_HEAD.finditer(body):
            no = _chapter_head_number(m.group(3))
            if no is None or no in seen:
                continue
            seen.add(no)
            label = re.sub(r"\s+", " ", _strip_tags(m.group(0))).strip()
            if label:
                out.append((i, label))
    # numbers must climb with the pages, or this is not a chapter sequence
    if len(out) < 3:
        return []
    nums = [_chapter_head_number(CHAPTER_HEAD.search(bodies[i]).group(3))
            for i, _ in out]
    if any(b <= a for a, b in zip(nums, nums[1:])):
        return []
    return out
