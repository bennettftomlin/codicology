"""The book's notes, linked both ways where the binding is certain: notes
sections and their groups, body calls aligned with entries chapter by
chapter, and footnotes at a page's foot.
"""
from __future__ import annotations

import re

from .contents import BOLD_HEAD_BLOCK, _NUMBER_WORD, _chapter_head_number
from .markup import BODY_MARKER, _roman_to_int, _strip_tags
from .model import Page


def footnote_share(pages: "list[Page]") -> "list[float]":
    """For each page, of the words from its first Footnote block on, the
    share in Footnote blocks (0 with none)."""
    out = []
    for p in pages:
        first = next((k for k, b in enumerate(p.blocks) if b.label == "Footnote"), None)
        if first is None:
            out.append(0.0)
            continue
        words = lambda b: len(_strip_tags(b.html).split()) if b.html else 0
        after = sum(words(b) for b in p.blocks[first:])
        out.append(sum(words(b) for b in p.blocks[first:] if b.label == "Footnote") / after
                   if after else 0.0)
    return out


NOTE_ENTRY = re.compile(r"<p>\s*<sup>\s*(\d{1,3})\s*</sup>")


# The designation must be the whole heading: "A Note on the Text" is not a
# notes section. "Source Notes" is left out: field manuals key them by page.
_NOTES_WORDS = r"(?:(?:FOOT|END|REFERENCE)[\s-]*)?NOTES?"


NOTES_HEAD = re.compile(rf"<h\d[^>]*>\s*{_NOTES_WORDS}\s*</h\d>", re.I)


# Also admits REFERENCES, for finding where the back-of-book notes start
# only. Not for counting notes sections: a repeated REFERENCES head is
# usually a running head over one section, not chapter endnotes.
NOTES_SECTION_HEAD = re.compile(
    rf"<h\d[^>]*>\s*(?:{_NOTES_WORDS}|REFERENCES?)\s*</h\d>", re.I)


# The names a notes section gives its groups, front and back matter
# included: groups pair by position, so one missed group shifts every
# pairing after it.
GROUP_NAMES = (r"(?:NOTES\s+(?:TO|FOR)\s+(?:THE\s+)?)?"
               r"(?:CHAPTER\s+[A-Z\-]+|CHAPTER\s+\d{1,3}"
               r"|INTRODUCTION|PREFACE|PROLOGUE|FOREWORD|FORWARD"
               r"|CONCLUSION|EPILOGUE|AFTERWORD|POSTSCRIPT)")


# Inline markup may wrap the words. The designation must be the whole
# heading.
GROUP_HEAD = re.compile(
    r"<(h[1-6]|p)\b[^>]*>\s*(?:<[^/][^>]*>\s*)*"
    r"(" + GROUP_NAMES + r")"
    r"\s*(?:</[a-zA-Z]+>\s*)*</\1>", re.I)


# A group head with the chapter's title after its number ("CHAPTER 3. THE
# PRESS"). Must be a heading (a paragraph opening "Chapter 3: see" is a
# note), and a mark must stand between number and title.
GROUP_HEAD_TITLED = re.compile(
    r"<(h[1-6])\b[^>]*>\s*(?:<[^/][^>]*>\s*)*"
    rf"CHAPTER\s+(\d{{1,3}}|[IVXL]{{1,7}}|{_NUMBER_WORD})(?!\w)"
    r"\s*[.:—–-]\s*\S", re.I)


# A group headed by a section designation alone ("[I.ii]"): the whole
# heading must be numerals joined by full stops, bracketed or not.
_SECTION_NUMERAL = r"(?:[IVXL]{1,7}|[ivxl]{1,7}|\d{1,3})"


GROUP_HEAD_SECTION = re.compile(
    r"<(h[1-6])\b[^>]*>\s*(?:<[^/][^>]*>\s*)*"
    rf"[\[(]?\s*{_SECTION_NUMERAL}(?:\s*\.\s*{_SECTION_NUMERAL})+\s*[\])]?"
    r"\s*(?:</[a-zA-Z]+>\s*)*</\1>")


_HEAD_THEN_FIRST = re.compile(
    r"<(h[1-6])\b[^>]*>(?:(?!</\1>).){1,300}</\1>\s*"
    r"(?:<(?:ol|ul)\b[^>]*>\s*)?<(?:p|li)\b[^>]*>\s*(?:<sup>\s*)?1"
    r"(?:\.|\s*</sup>|\s+(?=[^\W\d_]|<a\b))",
    re.S)


def _notes_follow(bodies: list[str], page: int, pos: int) -> bool:
    """Whether what stands under a NOTES head is notes: a numbered entry,
    in any dress the parsers read, before the page after next begins. The
    word alone may head a caution or a note on terms."""
    under = bodies[page][pos:]
    if page + 1 < len(bodies):
        under += bodies[page + 1]
    return any(pat.search(under) for pat in (
        NOTE_ENTRY, NOTE_ENTRY_PLAIN, NOTE_ENTRY_LI, NOTE_ENTRY_BARE))


# A plain paragraph saying "Notes" is weaker evidence than a heading, so it
# counts only where the entries under it run 1, 2, 3.
PARA_NOTES_HEAD = re.compile(
    rf"<p[^>]*>\s*(?:<(b|i|strong|em)>\s*)?{_NOTES_WORDS}\s*(?:</\1>\s*)?</p>",
    re.I)


def _counts_from_one(bodies: list[str], page: int, pos: int) -> bool:
    # the rest of the page: a first note can run to a paragraph
    tail = bodies[page][pos:]
    ns = [n for _, n in sorted(
        (m.start(), int(m.group(1)))
        for pat in (NOTE_ENTRY, NOTE_ENTRY_PLAIN, NOTE_ENTRY_LI)
        for m in pat.finditer(tail))]
    return ns[:3] == [1, 2, 3]


# A notes head right after a table (at most a source line or two between)
# is the table's own notes, not a notes section.
_TABLE_TAIL = re.compile(
    r"</table>\s*(?:</div>\s*)?(?:<p\b[^>]*>(?:(?!</?(?:p|h\d|table)\b).){0,600}</p>\s*){0,2}$",
    re.S | re.I)


def _under_a_table(body: str, pos: int) -> bool:
    return bool(_TABLE_TAIL.search(body[:pos]))


def notes_head_on(bodies: list[str], page: int, pattern=None):
    """The first NOTES head on this page that notes follow, or None."""
    for m in (pattern or NOTES_HEAD).finditer(bodies[page]):
        if _under_a_table(bodies[page], m.start()):
            continue
        if _notes_follow(bodies, page, m.end()):
            return m
    if pattern is None:
        for m in PARA_NOTES_HEAD.finditer(bodies[page]):
            if _under_a_table(bodies[page], m.start()):
                continue
            if _counts_from_one(bodies, page, m.end()):
                return m
    return None


def count_notes_heads(bodies: list[str]) -> int:
    """How many pages open a notes section."""
    return sum(1 for i in range(len(bodies)) if notes_head_on(bodies, i))


def notes_section_start(bodies: list[str]) -> "int | None":
    """The page the back-of-book notes begin on: the first notes head that
    notes follow, else the first notes head at all."""
    first = None
    for i, b in enumerate(bodies):
        if not NOTES_SECTION_HEAD.search(b):
            continue
        if notes_head_on(bodies, i, NOTES_SECTION_HEAD):
            return i
        if first is None:
            first = i
    return first


def _bare_numbered(bodies: list[str], start: int) -> bool:
    """Whether the notes section opening at START numbers its entries bare,
    "1 Source…": at least ten such entries (a few may be figure labels), and
    none in any other dress before the section ends."""
    rank = re.search(rf"<(h[1-6])[^>]*>\s*{_NOTES_WORDS}\s*</\1>",
                     bodies[start], re.I)
    stop = rf"<{rank.group(1)}[^>]*>" if rank else r"<h1[^>]*>"
    bare = 0
    for i in range(start, len(bodies)):
        if i > start and re.search(stop, bodies[i], re.I):
            break
        if any(p.search(bodies[i]) for p in (NOTE_ENTRY, NOTE_ENTRY_PLAIN,
                                              NOTE_ENTRY_LI, NOTE_ENTRY_BR)):
            return False
        bare += len(NOTE_ENTRY_BARE.findall(bodies[i]))
    return bare >= 10


def parse_notes_section(bodies: list[str], title_heads: bool = False
                        ) -> tuple[int, list[list[tuple[int, int, int]]]]:
    """
    The book's endnotes, grouped as the book groups them.

    Returns (first_notes_page, groups) where each group is the notes of one
    chapter, in order, as (page_index, number, match_start). A note is a
    paragraph that opens with its number; a call in prose never does.
    """
    start = notes_section_start(bodies)
    if start is None:
        return -1, []
    bare = _bare_numbered(bodies, start)
    entry_pats = (NOTE_ENTRY_PLAIN, NOTE_ENTRY_LI) + (
        (NOTE_ENTRY_BARE,) if bare else ())
    groups: list[list[tuple[int, int, int]]] = []
    group_nos: list[int | None] = []
    current: list[tuple[int, int, int]] | None = None
    empty_streak = 0
    # The section is read first and grouped after, because one question
    # asked while grouping needs what comes next (_lists_inside_notes).
    stream: list[tuple[int, int, str, "int | None"]] = []
    seen_group = open_notes = False       # a group is open and has a note
    for i in range(start, len(bodies)):
        b = bodies[i]
        sup_notes = [(m.start(), "note", int(m.group(1))) for m in NOTE_ENTRY.finditer(b)]
        if sup_notes:
            sup_notes += _br_run_notes(b, sup=True)
        # a section that sets its notes as "1. Source…" rather than with a
        # superscript; only consulted where the superscript form is absent,
        # since "1. " also opens ordinary numbered lists in prose
        plain_notes = [] if sup_notes else \
            [(m.start(), "note", int(m.group(1)))
             for pat in entry_pats
             for m in pat.finditer(b)] + _br_run_notes(b, bare=bare)
        heads = []
        for m in GROUP_HEAD.finditer(b):
            heads.append((m.start(), "group", None))
        for pat in (GROUP_HEAD_NUMBERED, GROUP_HEAD_NUMBERED_B):
            for m in pat.finditer(b):
                heads.append((m.start(), "group", int(m.group(1))))
        for pat in (GROUP_HEAD_ROMAN, GROUP_HEAD_ROMAN_P):
            for m in pat.finditer(b):
                no = _roman_to_int(m.group(1))
                if no is not None:
                    heads.append((m.start(), "group", no))
        for m in GROUP_HEAD_TITLED.finditer(b):
            no = _chapter_head_number(m.group(2))
            if no is not None:
                heads.append((m.start(), "group", no))
        for m in GROUP_HEAD_SECTION.finditer(b):
            heads.append((m.start(), "group", None))
        # Any heading followed at once by entry 1 opens a group, but only
        # ahead of the first recognised group (a preface's, an epigraph's).
        # A section none of whose heads can be read is still refused.
        taken = {pos for pos, _, _ in heads}
        for m in _HEAD_THEN_FIRST.finditer(b):
            if m.start() not in taken \
                    and not NOTES_SECTION_HEAD.match(b, m.start()):
                heads.append((m.start(), "front", None))
        events = sorted(heads + sup_notes + plain_notes, key=lambda e: e[0])
        if i > start and not events and open_notes:
            # one event-less page may be a blank leaf inside the notes; two
            # in a row mean the notes have ended and this is the index
            empty_streak += 1
            if empty_streak >= 2:
                break
            continue
        empty_streak = 0
        for pos, kind, n in events:
            if kind == "group":
                seen_group, open_notes = True, False
            elif seen_group and kind != "front":
                open_notes = True
            stream.append((i, pos, kind, n))
    first_group = next((at for at, e in enumerate(stream) if e[2] == "group"),
                       None)
    stream = [(i, pos, "group" if title_heads or at < (first_group or 0)
               else None, n)
              if kind == "front" else (i, pos, kind, n)
              for at, (i, pos, kind, n) in enumerate(stream)]
    stream = [e for e in stream if e[2] is not None]
    skip = _lists_inside_notes(stream)
    for at, (i, pos, kind, n) in enumerate(stream):
        if at in skip:
            continue
        if kind == "group":
            current = []
            groups.append(current)
            group_nos.append(n)
        elif current is not None:
            if n == 1 and current and current[-1][1] > 1:
                # A return to 1 opens a new group where its head went
                # unread. Only a return to 1 after climbing past it: any
                # other failure to climb is a damaged entry.
                current = []
                groups.append(current)
                group_nos.append(None)
            current.append((i, n, pos))
    keep = [(no, g) for no, g in zip(group_nos, groups) if g]
    if not keep:
        solo = _ungrouped_notes(bodies, start)
        if solo:
            parse_notes_section.last_group_numbers = [None]
            return start, [solo]
    parse_notes_section.last_group_numbers = [no for no, _ in keep]
    return start, [g for _, g in keep]


def _lists_inside_notes(stream: list) -> set:
    """Which entries of a notes section are a numbered list inside a note,
    as positions in `stream` ((page, pos, kind, number), in reading order).

    A run climbing from 1 mid-group is such a list, not a new group, when
    the entry after it continues the interrupted numbering (note 15, a list,
    note 16).
    """
    skip: set = set()
    prev = None                 # the last note of the group being read
    at = 0
    while at < len(stream):
        _, _, kind, n = stream[at]
        if kind == "group":
            prev = None
            at += 1
            continue
        if n == 1 and prev is not None and prev > 1:
            end = at + 1
            while (end < len(stream) and stream[end][2] == "note"
                   and stream[end][3] == stream[end - 1][3] + 1):
                end += 1
            after = stream[end] if end < len(stream) else None
            if after and after[2] == "note" and after[3] == prev + 1:
                skip.update(range(at, end))
                at = end
                continue
        prev = n
        at += 1
    return skip


def _ungrouped_notes(bodies: list[str], start: int) -> list:
    """
    The whole notes section as one group, for a book that does not group.

    Safe only because the numbers must climb without restarting, so each is
    unique. The section ends at the next heading of the notes head's rank.
    """
    rank = re.search(rf"<(h[1-6])[^>]*>\s*{_NOTES_WORDS}\s*</\1>",
                     bodies[start], re.I)
    stop = rf"<{rank.group(1)}[^>]*>" if rank else r"<h1[^>]*>"
    bare = _bare_numbered(bodies, start)
    entry_pats = (NOTE_ENTRY_PLAIN, NOTE_ENTRY_LI) + (
        (NOTE_ENTRY_BARE,) if bare else ())
    entries: list[tuple[int, int, int]] = []
    for i in range(start, len(bodies)):
        if i > start and re.search(stop, bodies[i], re.I):
            break
        sup = [(m.start(), int(m.group(1))) for m in NOTE_ENTRY.finditer(bodies[i])]
        if sup:
            sup += [(pos, n) for pos, _kind, n in
                    _br_run_notes(bodies[i], sup=True)]
        plain = [] if sup else [(m.start(), int(m.group(1)))
                                for pat in entry_pats
                                for m in pat.finditer(bodies[i])] \
            + [(pos, n) for pos, _kind, n in _br_run_notes(bodies[i],
                                                            bare=bare)]
        entries += [(i, n, pos) for pos, n in sorted(sup + plain)]
    if len(entries) < 3:
        return []
    nums = [n for _, n, _ in entries]
    if any(b <= a for a, b in zip(nums, nums[1:])):
        return []
    return entries


def _entry_anchor(entry: str, note_id: str, back_href: str, n: int):
    """
    (span, replacement) anchoring a note entry's opening with its id and
    backlink, or None when no rendering matches; the caller must then leave
    the marker unlinked.
    """
    nm = NOTE_ENTRY.match(entry)
    if nm is not None:
        return nm.end(), (f'<p id="{note_id}"><sup><a href="{back_href}">'
                          f'{n}</a></sup>')
    pm = re.match(r"<(p|li)[^>]*>\s*(\d{1,3})\.", entry)
    if pm is not None:
        return pm.end(), (f'<{pm.group(1)} id="{note_id}">'
                          f'<a href="{back_href}">{n}.</a>')
    # A bare-numbered entry gets no full stop the book never printed.
    bare = re.match(r"<(p|li)[^>]*>\s*(\d{1,3})(?=\s)", entry)
    if bare is not None and int(bare.group(2)) == n:
        return bare.end(), (f'<{bare.group(1)} id="{note_id}">'
                            f'<a href="{back_href}">{n}</a>')
    # An entry in a <br/>-divided run: the number carries the id. Keep the
    # break and space, or two notes run together.
    bm = re.match(r"(<br\s*/?>)(\s*)(\d{1,3})\.", entry)
    if bm is not None:
        return bm.end(), (f'{bm.group(1)}{bm.group(2)}'
                          f'<a id="{note_id}" href="{back_href}">{n}.</a>')
    bb = re.match(r"(<br\s*/?>)(\s*)(\d{1,3})(?=\s)", entry)
    if bb is not None and int(bb.group(3)) == n:
        return bb.end(), (f'{bb.group(1)}{bb.group(2)}'
                          f'<a id="{note_id}" href="{back_href}">{n}</a>')
    # An item its list numbers has no figure to link; the item takes the id.
    lm = re.match(r"<li\b([^>]*)>", entry)
    if lm is not None and "id=" not in lm.group(1) \
            and not re.match(r"<li\b[^>]*>\s*(?:<[^>]+>\s*)*\d", entry):
        return lm.end(), f'<li{lm.group(1)} id="{note_id}">'
    sm = re.match(r"(<br\s*/?>)(\s*)<sup>\s*(\d{1,3})\s*</sup>", entry)
    if sm is not None:
        # the superscript stays; the number inside it becomes the anchor
        return sm.end(), (f'{sm.group(1)}{sm.group(2)}<sup>'
                          f'<a id="{note_id}" href="{back_href}">{n}</a></sup>')
    return None


# The entry walk may step over up to ENTRY_GAP lost entries, where the entry
# after the gap is followed by its own next number and none of the skipped
# numbers turns up later on the page. A lone higher number (a year, a page
# reference) is followed by nothing and is not taken.
ENTRY_GAP = 2


def _steps_over_a_lost_entry(n: int, expect: int, later: "list[int]",
                             next_page) -> bool:
    """Whether entry number n, met where `expect` was wanted, is the group
    going on past lost entries. `later` holds the entry numbers after it on
    its page; `next_page` gives those of the page after, asked only if
    needed."""
    if not (expect < n <= expect + ENTRY_GAP):
        return False
    if any(expect <= m < n for m in later):
        return False                    # a skipped number is there after all
    return (n + 1) in later or (n + 1) in next_page()


# An entry missing the full stop its neighbours have. A bare numeral is
# usually something else ("75 per cent"), so it is taken only in sequence.
def _bare_in_sequence(n: int, expect: int, taken: dict, after) -> bool:
    """Whether a bare-numbered entry n sits in sequence: n is wanted, n - 1
    was taken, and `after()` (the number of the next entry, dotted or
    superscript, on its page or the page after) is n + 1."""
    return n == expect and (n - 1) in taken and after() == n + 1


# Entries an <ol> numbers itself, its items carrying no figure: such an item
# is entry (start + its place).
_COUNTING_LIST = re.compile(
    r"<ol(?![^>]*list-style-type:\s*none)([^>]*)>((?:(?!</ol>).)*)</ol>", re.S)


CARRIED_WORDS = 60      # the end of a note carried over, before the list


def _counted_list_entries(body: str, carry_from: "int | None" = None
                          ) -> "list[tuple[int, int]]":
    """(position, number) of each item a numbering list numbers itself.

    `carry_from` is the number the notes being read have reached, where this
    page goes on with a section begun on an earlier one."""
    out = []
    for lm in _COUNTING_LIST.finditer(body):
        # Only a list directly under the notes head counts from its own
        # start. One opening a later page (only a carried note's end before
        # it) counts on from the notes before it.
        heads = [m.end() for pat in (NOTES_HEAD, PARA_NOTES_HEAD)
                 for m in pat.finditer(body, 0, lm.start())]
        carried = None
        if not heads or len(_strip_tags(body[max(heads):lm.start()]).split()) > 12 \
                or re.search(r"<li\b", body[max(heads):lm.start()]):
            before = body[:lm.start()]
            if carry_from is None or heads or re.search(r"<li\b", before) \
                    or any(p.search(before) for p in
                           (NOTE_ENTRY, NOTE_ENTRY_PLAIN, NOTE_ENTRY_LI)) \
                    or len(_strip_tags(before).split()) > CARRIED_WORDS:
                continue
            carried = carry_from
        items = list(re.finditer(r"<li\b[^>]*>", lm.group(2)))
        texts = [lm.group(2)[it.end():it.end() + 12] for it in items]
        if len(items) < 2 or any(re.match(r"\s*(?:<[^>]+>\s*)*\d", t)
                                 for t in texts):
            continue
        start = re.search(r'start="(\d+)"', lm.group(1))
        first = carried if carried is not None else \
            int(start.group(1)) if start else 1
        base = lm.start(2)
        out += [(base + it.start(), first + k) for k, it in enumerate(items)]
    return out


# A heading that may open another part of the book (see link_chapter_notes).
_PART_HEAD = re.compile(r"<h([1-6])\b")


def link_chapter_notes(bodies: list[str], dropped: set) -> dict:
    """
    Chapter-endnotes layout: a "Notes" section closes each chapter, entries
    numbered from 1, markers in the chapter body before it.

    Markers between one section and the next belong to the next. Entries
    may run past the section's first page only while their numbers ascend
    by one, so a numbered list in the next chapter's prose is not taken.
    """
    stats = {"linked": 0, "unlinked": 0, "sections": 0}
    # Every Notes head a page holds: a short chapter's notes can share a page.
    heads = []
    for i in range(len(bodies)):
        found = [(i, m.start()) for m in NOTES_HEAD.finditer(bodies[i])
                 if _notes_follow(bodies, i, m.end())]
        if not found:
            m = notes_head_on(bodies, i)
            found = [(i, m.start())] if m else []
        heads += found
    # A section whose notes heading was lost: a chapter designation followed
    # at once by entries 1, 2, 3 (so a chapter's opening page never counts).
    head_pages = {i for i, _ in heads}
    for i, b in enumerate(bodies):
        if i in head_pages:
            continue
        for gm in GROUP_HEAD.finditer(b):
            tail = b[gm.end():gm.end() + 400]
            ns = [n for _, n in sorted(
                (m.start(), int(m.group(1)))
                for pat in (NOTE_ENTRY, NOTE_ENTRY_PLAIN, NOTE_ENTRY_LI)
                for m in pat.finditer(tail))]
            if ns[:3] == [1, 2, 3]:
                heads.append((i, gm.start()))
                break
    heads.sort()
    if len(heads) < 2:
        return stats
    edits: dict[int, list[tuple[int, int, str]]] = {}
    prev_end = (-1, 0)                 # where the previous section's notes end
    for k, (hp, hpos) in enumerate(heads):
        # entries: from just past the head, across pages while numbers ascend
        entries: dict[int, tuple[int, int]] = {}
        carried: dict[tuple[int, int], int] = {}   # counted on from earlier notes
        expect = 1
        pi, from_pos = hp, hpos
        # This section's notes end at the next section's head, or at the
        # first heading after this one of its rank or higher.
        stop_at = heads[k + 1] if k + 1 < len(heads) else (len(bodies), 0)
        own = re.match(r"<h([1-6])\b", bodies[hp][hpos:])
        rank = int(own.group(1)) if own else 2
        for spi in range(hp, min(stop_at[0] + 1, len(bodies))):
            for hm in _PART_HEAD.finditer(bodies[spi]):
                if (spi, hm.start()) > (hp, hpos) and (spi, hm.start()) < stop_at \
                        and int(hm.group(1)) <= rank \
                        and not NOTES_HEAD.match(bodies[spi], hm.start()):
                    stop_at = (spi, hm.start())
                    break
            else:
                continue
            break

        def inside(page: int, pos: int) -> bool:
            return not (page == hp and pos < from_pos) and (page, pos) < stop_at
        def entries_on(page: int) -> "list[tuple[int, int]]":
            # all entry forms gathered first, then walked in page order with
            # one counter: a page may alternate forms
            return sorted(
                [(m.start(), int(m.group(1)))
                 for pat in (NOTE_ENTRY, NOTE_ENTRY_PLAIN, NOTE_ENTRY_LI)
                 for m in pat.finditer(bodies[page])
                 if inside(page, m.start())]
                + [(pos, n) for pos, n in counted(page)
                   if inside(page, pos)],
                key=lambda t: t[0])

        def counted(page: int) -> "list[tuple[int, int]]":
            got = _counted_list_entries(bodies[page])
            if page > hp:
                own = {pos for pos, _ in got}
                carried_on = [(pos, n) for pos, n in _counted_list_entries(
                    bodies[page], carry_from=expect) if pos not in own]
                carried.update(((page, pos), n) for pos, n in carried_on)
                got += carried_on
            return got

        def bare_on(page: int) -> "list[tuple[int, int]]":
            return [(m.start(), int(m.group(1)))
                    for m in NOTE_ENTRY_BARE.finditer(bodies[page])
                    if inside(page, m.start())]

        while pi < len(bodies):
            found_here = False
            matches = entries_on(pi)
            following = (lambda: [m for _, m in entries_on(pi + 1)]
                         if pi + 1 < len(bodies)
                         and not (k + 1 < len(heads) and pi + 1 > heads[k + 1][0])
                         else [])
            walk = sorted([(pos, n, j) for j, (pos, n) in enumerate(matches)]
                          + [(pos, n, None) for pos, n in bare_on(pi)])
            if pi > hp and walk and BODY_MARKER.search(
                    bodies[pi][:walk[0][0]]) and (not entries
                                                  or walk[0][1] != expect):
                # the next chapter's prose, its calls first. Not where the
                # page's first entry is the next: a carried note can hold a
                # raised figure.
                break
            if pi > hp and walk and walk[0][1] != expect \
                    and walk[0][2] is not None and not _steps_over_a_lost_entry(
                        walk[0][1], expect,
                        [m for _, m in matches[walk[0][2] + 1:]], following):
                # Notes go on over a page with the next number; otherwise
                # the page is the next chapter's.
                break
            for pos, n, j in walk:
                if j is None:
                    def after(pos=pos):
                        nxt = [m for p, m in matches if p > pos] or following()
                        return nxt[0] if nxt else None
                    taken = _bare_in_sequence(n, expect, entries, after)
                else:
                    taken = n == expect or _steps_over_a_lost_entry(
                        n, expect, [m for _, m in matches[j + 1:]], following)
                if taken:
                    entries.setdefault(n, (pi, pos))
                    expect = n + 1
                    found_here = True
            if not found_here and pi > hp:
                break
            pi += 1
            if k + 1 < len(heads) and pi > heads[k + 1][0]:
                break                       # never read into the next section
        # markers: strictly the body between the previous section's notes
        # and this head
        markers = []
        for bpi in range(max(prev_end[0], 0), hp + 1):
            for m in BODY_MARKER.finditer(bodies[bpi]):
                if (bpi, m.start()) <= prev_end or (bpi, m.start()) >= (hp, hpos):
                    continue
                if bodies[bpi][:m.start()].rstrip().endswith("<p>"):
                    continue                # an entry, not a marker
                markers.append((bpi, int(m.group(1)), m.start()))
        # where this section's notes end: past its last entry's paragraph
        last = max(entries.values(), default=None)
        if last is None:
            prev_end = (hp, len(bodies[hp]))
        else:
            close = re.compile(r"</(?:p|li)>").search(bodies[last[0]], last[1])
            prev_end = (last[0], close.start() if close else last[1])
        # A list counted on from earlier notes is kept only if the section
        # ends on the chapter's last call; otherwise a lost entry has put
        # every later note one out.
        on = sorted(n for n, at in entries.items() if carried.get(at) == n)
        if on and markers and max(entries) != max(n for _, n, _ in markers):
            entries = {n: at for n, at in entries.items() if n < on[0]}
        if not entries or not markers:
            continue
        stats["sections"] += 1
        seen: set[int] = set()
        for (bpi, n, pos) in markers:
            target = entries.get(n)
            if target is None or bpi in dropped:
                stats["unlinked"] += 1
                continue
            tpi, tpos = target
            ref_id, note_id = f"ref-c{k}-{n}", f"note-c{k}-{n}"
            first = n not in seen
            if first:
                anchored = _entry_anchor(bodies[tpi][tpos:], note_id,
                                         f"page_{bpi:04d}.xhtml#{ref_id}", n)
                if anchored is None:
                    stats["unlinked"] += 1
                    continue
                span, back = anchored
                edits.setdefault(tpi, []).append((tpos, tpos + span, back))
                seen.add(n)
            mm = BODY_MARKER.match(bodies[bpi][pos:])
            id_attr = f' id="{ref_id}"' if first else ""
            new_html = (f'<sup><a epub:type="noteref"{id_attr} '
                        f'href="page_{tpi:04d}.xhtml#{note_id}">{n}</a></sup>')
            edits.setdefault(bpi, []).append((pos, pos + mm.end(), new_html))
            stats["linked"] += 1
    for pi, page_edits in edits.items():
        b = bodies[pi]
        for a, z, new_html in sorted(page_edits, reverse=True):
            b = b[:a] + new_html + b[z:]
        bodies[pi] = b
    return stats


def find_body_marker_groups(bodies: list[str], stop: int,
                            climbed: int = 1, headless: bool = False
                            ) -> list[list[tuple[int, int, int]]]:
    """
    Superscript markers in the prose, split into chapters by their own resets
    to 1.

    `climbed` is how far the run before a 1 must have got for it to open a
    chapter. No one value suits every book (two 1s in a row may be a
    one-note chapter or a re-citation), so the caller tries several and the
    notes section decides; see `_best_body_groups`.

    `headless` also opens a chapter where the numbers fall to 2 or 3 and
    keep climbing (a lost 1); a re-citation falls and comes straight back.
    """
    # flatten first: the reset test needs one-marker lookahead
    stream: list[tuple[int, int, int]] = []
    for i in range(max(0, stop)):
        for m in BODY_MARKER.finditer(bodies[i]):
            if bodies[i][:m.start()].rstrip().endswith("<p>"):
                continue               # a note entry, not a marker
            stream.append((i, int(m.group(1)), m.start()))
    groups: list[list[tuple[int, int, int]]] = []
    current: list[tuple[int, int, int]] = []
    prev = 0
    for k, (i, n, pos) in enumerate(stream):
        # A chapter start resets to exactly 1 and stays low; a re-citation
        # dips and returns high, so the marker after a 1 decides.
        nxt = stream[k + 1][1] if k + 1 < len(stream) else None
        if n == 1 and prev >= climbed and (nxt is None or nxt <= 3):
            if current:
                groups.append(current)
            current = []
        elif headless and 1 < n <= 3 and prev >= n + 5 \
                and k + 2 < len(stream) \
                and n < nxt < stream[k + 2][1] <= n + 4:
            if current:
                groups.append(current)
            current = []
        current.append((i, n, pos))
        prev = n
    if current:
        groups.append(current)
    return groups


NOTE_ENTRY_PLAIN = re.compile(r"<p>\s*(\d{1,3})\.\s+\S")


# The layout pass may render some notes pages as lists; both forms must parse.
NOTE_ENTRY_LI = re.compile(r"<li[^>]*>\s*(\d{1,3})\.\s+\S")


# An entry number with no full stop: "1  James Joyce, Ulysses…". Too ordinary
# to trust everywhere, so read only where _bare_numbered says so.
NOTE_ENTRY_BARE = re.compile(
    r"<(?:p|li)[^>]*>\s*(\d{1,3})\s+(?=[^\W\d_]|[‘“'\"(\[<])")


# A run of notes set as one paragraph, its entries divided by <br/>.
NOTE_ENTRY_BR = re.compile(r"<br\s*/?>\s*(\d{1,3})\.\s+\S")


# The same run with superscript numbers and no period.
NOTE_ENTRY_BR_SUP = re.compile(r"<br\s*/?>\s*<sup>\s*(\d{1,3})\s*</sup>")


# And with bare numbers: "<p>59 Shaw,<br/>60 Inalcik,…".
NOTE_ENTRY_BR_BARE = re.compile(
    r"<br\s*/?>\s*(\d{1,3})\s+(?=[^\W\d_]|[‘“'\"(\[<])")


def _br_run_notes(body: str, sup: bool = False, bare: bool = False) -> list:
    """The note entries a paragraph hides behind its <br/>s, as (position of
    the <br/>, "note", number).

    `sup` and `bare` pick the rendering; a run is read only in the dress its
    own first entry wears. The paragraph must open as a note entry and every
    number must climb, or none of its lines is taken: a run read half-way
    would end its group early.
    """
    head, tail = ((NOTE_ENTRY, NOTE_ENTRY_BR_SUP) if sup
                  else (NOTE_ENTRY_BARE, NOTE_ENTRY_BR_BARE) if bare
                  else (NOTE_ENTRY_PLAIN, NOTE_ENTRY_BR))
    out = []
    for block in re.finditer(r"<p\b[^>]*>.*?</p>", body, re.S):
        opening = head.match(block.group(0))
        if opening is None:
            continue
        run = [(block.start() + m.start(), int(m.group(1)))
               for m in tail.finditer(block.group(0))]
        if not run:
            continue
        nums = [int(opening.group(1))] + [n for _, n in run]
        if any(b <= a for a, b in zip(nums, nums[1:])):
            continue
        out += [(pos, "note", n) for pos, n in run]
    return out


# The period is optional: "1 capital and crises".
GROUP_HEAD_NUMBERED = re.compile(r"<h\d[^>]*>\s*(\d{1,2})\.?\s+\S")


GROUP_HEAD_NUMBERED_B = re.compile(r"<b>\s*(\d{1,2})\.\s+\S")


GROUP_HEAD_ROMAN = re.compile(r"<h\d[^>]*>\s*([IVXL]{1,6})\.\s")


# A roman group head set as a paragraph. A carried note also opens a
# paragraph, so the block must be short, stand alone, and not open with an
# author's initials ("I. V. Stalin").
GROUP_HEAD_ROMAN_P = re.compile(
    r"<p[^>]*>\s*([IVXL]{1,6})\.\s+(?![A-Z]\.)(?:<[^>]+>|[^<]){1,70}</p>")


def normalize_note_heads(bodies: list[str]) -> int:
    """
    Promote standalone bold blocks the notes parser reads as group heads to
    <h2>, on notes-section pages that carry entries.
    """
    start = notes_section_start(bodies)
    if start is None:
        return 0
    changed = 0
    for i in range(start, len(bodies)):
        b = bodies[i]
        if not (NOTE_ENTRY.search(b) or NOTE_ENTRY_PLAIN.search(b)
                or NOTE_ENTRY_LI.search(b)):
            continue

        def promote(m):
            nonlocal changed
            changed += 1
            return f"{m.group(1)}{m.group(2)}<h2>{m.group(3)}. {m.group(4)}</h2>"

        bodies[i] = BOLD_HEAD_BLOCK.sub(promote, b)
    return changed


FOOTNOTE_SYMBOLS = ("\\*\\*", "\\*", "†", "‡")


# A paragraph shaped like a foot: opening with its marker (plain or
# superscript, perhaps already linked by the symbol pass), then saying
# something.
FOOT_MARK = r"(?:<sup>\s*)?(?:<a[^>]*>)?\s*(?:\*{1,2}|†|‡|\d{1,3}[.)]?)\s*" \
            r"(?:</a>)?\s*(?:</sup>)?"


FOOT_SHAPE = re.compile(r"<p[^>]*>\s*" + FOOT_MARK + r"\s*\S")


# The same with its number captured. A raised number needs no space after it.
FOOT_ENTRY = re.compile(r"<(p|li)\b[^>]*>\s*(?:<sup>\s*)?(\d{1,3})[.)]?\s*"
                        r"(?:</sup>\s*|\s+)(?=\S)")


def _looks_like_foot_block(below: str) -> bool:
    """
    Is what follows the rule a footnote block, judged by shape alone: no
    heading, opening with a foot, and nearly all its words in foot-shaped
    paragraphs?
    """
    if re.search(r"<h[1-6][\s>]", below):
        return False
    first = re.search(r"<(p|ol|ul|table|figure|blockquote)[^>]*>", below)
    if first is not None and first.group(1) in ("ol", "ul"):
        items = re.findall(r"<li\b[^>]*>(.{0,40})", below, re.S)
        return bool(items) and all(
            re.match(r"\s*" + FOOT_MARK + r"\s*\S", t) for t in items) \
            and not re.search(r"<p\b", below[first.start():])
    if first is None or first.group(1) != "p":
        return False
    if not FOOT_SHAPE.match(below[first.start():]):
        return False
    total = len(_strip_tags(below).split())
    if not total:
        return False
    shaped = sum(len(_strip_tags(m.group(0)).split())
                 for m in re.finditer(r"<p[^>]*>.*?</p>", below, re.S)
                 if FOOT_SHAPE.match(m.group(0)))
    return shaped >= 0.8 * total


def _foot_block_without_a_rule(body: str) -> int:
    """
    Where the feet begin on a page the layout gave no rule, or 0 if unsure.

    The block is the trailing run of paragraphs that lead with a superscript
    (prose never does), and counts only with real prose above it: a page of
    nothing but numbered paragraphs is a list or a notes page.
    """
    # The feet may be a list closing the page, every item opening with its
    # number.
    tail = re.search(r"<ol\b[^>]*>((?:(?!</ol>).)*)</ol>\s*$", body, re.S)
    if tail:
        items = re.findall(r"<li\b[^>]*>(.{0,40})", tail.group(1), re.S)
        if items and all(re.match(r"\s*(?:<sup>\s*)?\d{1,3}(?:\s*</sup>|[.)]?\s)", t)
                         for t in items) \
                and len(_strip_tags(body[:tail.start()]).split()) >= 30:
            return tail.start()
    paras = list(re.finditer(r"<p[^>]*>.*?</p>", body, re.S))
    if len(paras) < 2:
        return 0
    lead = re.compile(r"<p[^>]*>\s*<sup>\s*\d{1,3}\s*</sup>\s*\S")
    k = len(paras)
    while k > 0 and lead.match(paras[k - 1].group(0)):
        k -= 1
    if k == len(paras) or k == 0:
        return 0                      # no trailing run, or the whole page
    # anything after the last body paragraph belongs to the block
    start = paras[k - 1].end()
    body_words = len(_strip_tags(body[:start]).split())
    foot_words = len(_strip_tags(body[start:]).split())
    if body_words < 30 or not foot_words:
        return 0                      # too little page above to be a page
    return start


# A foot printed with a plain number, "20 Kurt W. Weitzmann…".
_BARE_FOOT = re.compile(r"<p[^>]*>\s*(\d{1,3})\s+(?=[^\W\d_]|[‘“'\"(\[<])")


def _bare_feet_without_a_rule(body: str) -> int:
    """Where the feet begin on a page with no rule whose feet are numbered
    plainly, or 0.

    A plain number opening a paragraph is too ordinary to take alone: the
    run's numbers must climb by one (at most one unnumbered paragraph
    between) and each be raised exactly once in the page above."""
    paras = list(re.finditer(r"<p[^>]*>.*?</p>", body, re.S))
    if len(paras) < 2:
        return 0
    k, run, loose = len(paras), [], 0
    while k > 0:
        m = _BARE_FOOT.match(paras[k - 1].group(0))
        if m:
            run.append(int(m.group(1)))
            loose = 0
        elif run and loose == 0:
            loose = 1
        else:
            break
        k -= 1
    k += loose                    # a loose paragraph at the top is above the run
    run.reverse()
    if not run or k == 0 or any(b != a + 1 for a, b in zip(run, run[1:])):
        return 0
    start = paras[k].start()
    above = body[:start]
    if len(_strip_tags(above).split()) < 30:
        return 0
    raised = [int(n) for n in re.findall(r"<sup>\s*(\d{1,3})\s*</sup>", above)]
    if any(raised.count(n) != 1 for n in run):
        return 0
    return start


_ENDS_A_SENTENCE = re.compile(r"[.!?…:;][”’\"')\]]*\s*$")


def _carried_over_tail(below: str, before: str, labelled: bool = False) -> int:
    """Where a page's own notes begin, past the end of a note the page
    before could not finish; 0 if the foot block does not open that way.

    The tail is one or two unnumbered paragraphs. It counts as a tail when
    the page before's last note stops mid-sentence, the paragraph starts
    mid-sentence, or the layout called nearly everything under the rule a
    footnote (`labelled`).
    """
    paras = list(re.finditer(r"<p[^>]*>.*?</p>", below, re.S))
    k = next((j for j, m in enumerate(paras) if FOOT_SHAPE.match(m.group(0))),
             None)
    if k is None or not 1 <= k <= 2:
        return 0
    if _strip_tags(below[:paras[0].start()]).strip() \
            or re.search(r"<(?:h[1-6]|table|ul|ol|figure)\b",
                         below[:paras[k].start()]):
        return 0
    first = _strip_tags(paras[0].group(0)).strip()
    if not first:
        return 0
    last = [m.group(0) for m in re.finditer(r"<p[^>]*>.*?</p>",
                                            before.split("<hr/>", 1)[-1], re.S)]
    unfinished = bool(last) and "<hr/>" in before \
        and not _ENDS_A_SENTENCE.search(_strip_tags(last[-1]).strip())
    if not (unfinished or first[0].islower() or labelled):
        return 0
    return paras[k].start()


_SUP_FOOT = re.compile(r"<p[^>]*>\s*<sup>\s*(\d{1,3})\s*</sup>\s*\S")


def _answered_feet(above: str, below: str) -> bool:
    """Whether what is under a rule is the page's feet because the page
    answers them one for one, whatever else the notes hold (tables, lists,
    a carried tail).

    Under the rule, no heading, and paragraphs opening with raised numbers
    climbing by one that match exactly the numbers raised above it. At
    least two: one call and one note answer each other too easily."""
    if re.search(r"<h[1-6][\s>]", below):
        return False
    feet = [int(m.group(1)) for m in _SUP_FOOT.finditer(below)]
    if not feet or any(b != a + 1 for a, b in zip(feet, feet[1:])):
        return False
    raised = [int(n) for n in re.findall(r"<sup>\s*(\d{1,3})\s*</sup>", above)]
    return sorted(raised) == feet and len(feet) >= 2


# How much of what follows the rule the layout must have called footnotes
# for its word to stand in for the block's shape.
FOOT_LABELLED = 0.9


def _opens_with_a_foot(below: str) -> bool:
    first = re.search(r"<(p|ol|ul|table|figure|blockquote|h[1-6])[^>]*>", below)
    return first is not None and first.group(1) == "p" \
        and bool(FOOT_SHAPE.match(below[first.start():]))


# A table's own notes: straight after it, paragraphs opening with
# superscripts numbered from one, answering superscripts in its cells.
TABLE_NOTE = re.compile(r"\s*<p[^>]*>\s*<sup>\s*(\d{1,3})\s*</sup>\s*\S.*?</p>",
                        re.S)
_TABLE = re.compile(r"<table\b[^>]*>.*?</table>", re.S)
_CELL_CALL = re.compile(r"<sup>\s*(\d{1,3})\s*</sup>")
TITLE_WORDS = 40        # a table's title line, not a paragraph of prose


# Or marked with symbols: paragraphs each opening with a different one of
# *, **, †, ‡, each set after a word in the table and nowhere else on the page.
TABLE_SYMBOL_NOTE = re.compile(r"\s*<p[^>]*>\s*(\*\*|\*|†|‡)(?![*†‡])\s*\S.*?</p>",
                               re.S)


def _link_symbol_notes(body: str, notes: list, lo: int, hi: int, pos: int,
                       pi: int, t: int, edits: list, claimed: list) -> None:
    """Add to EDITS what links each symbol note in NOTES to its calls: the
    symbol set after a word between LO and HI (the table and its title
    line), and nowhere else on the page outside LO..POS."""
    text_spans = [(x.start(), x.end()) for x in re.finditer(r"[^<]+", body)]

    def in_text(a):
        return any(s <= a < e for s, e in text_spans)
    for k, m in enumerate(notes):
        sym = m.group(1)
        call = re.compile(rf"(?:(?<=[^\s*†‡<>])|(?<=[^\s*†‡<>] ))(?<!\*)"
                          rf"{re.escape(sym)}(?![*†‡])")
        inside = [c for c in call.finditer(body, lo, hi) if in_text(c.start())]
        outside = [c for c in call.finditer(body) if in_text(c.start())
                   and not (lo <= c.start() < pos)]
        if not inside or outside:
            continue
        nid, rid = f"tn-p{pi}-t{t}-s{k + 1}", f"tnref-p{pi}-t{t}-s{k + 1}"
        open_ = body.rfind("<p", 0, m.start(1))
        head = re.match(r"<p[^>]*>\s*" + re.escape(sym), body[open_:])
        edits.append((open_, open_ + head.end(),
                      f'<p id="{nid}"><a href="#{rid}">{sym}</a>'))
        for j, c in enumerate(inside):
            id_attr = f' id="{rid}"' if j == 0 else ""
            edits.append((c.start(), c.end(),
                          f'<sup><a epub:type="noteref"{id_attr} '
                          f'href="#{nid}">{sym}</a></sup>'))
            claimed.append((c.start(), c.end()))


def _table_notes(body: str, pi: int) -> "tuple[str, int]":
    """Link each table's notes on page PI to the calls in that table.

    Notes climb by one from one or each carry a different symbol (the two
    may mix), and are called from the table or its title line. A note cited
    from several cells is linked from each. A number also raised elsewhere
    on the page is left alone."""
    edits: list[tuple[int, int, str]] = []
    claimed: list[tuple[int, int]] = []      # call spans this pass took
    for t, tm in enumerate(_TABLE.finditer(body)):
        notes, syms, pos = [], [], tm.end()
        while True:
            m = TABLE_NOTE.match(body, pos)
            if m and int(m.group(1)) == len(notes) + 1:
                notes.append(m)
                pos = m.end()
                continue
            m = TABLE_SYMBOL_NOTE.match(body, pos)
            if m and m.group(1) not in [x.group(1) for x in syms]:
                syms.append(m)
                pos = m.end()
                continue
            break
        if not notes and not syms:
            continue
        # the title line: the block that ends where the table begins
        lo = tm.start()
        title = re.search(r"<p[^>]*>(?:(?!<p[\s>]).)*</p>\s*$",
                          body[max(0, lo - 600):lo], re.S)
        if title is not None and not TABLE_NOTE.match(title.group(0)) \
                and not TABLE_SYMBOL_NOTE.match(title.group(0)) \
                and len(_strip_tags(title.group(0)).split()) <= TITLE_WORDS:
            lo -= len(title.group(0))
        # a symbol on the title line, but not on a sentence of prose above
        # the table, which may be calling a note of its own
        sym_lo = lo if title is None or lo == tm.start() or not re.search(
            r"[.!?:;][”’\"')\]]*$", _strip_tags(title.group(0)).strip()) else tm.start()
        _link_symbol_notes(body, syms, sym_lo, tm.end(), pos, pi, t, edits, claimed)
        calls: dict[int, list] = {}
        for c in _CELL_CALL.finditer(body, lo, tm.end()):
            calls.setdefault(int(c.group(1)), []).append(c)
        outside = {}
        for c in _CELL_CALL.finditer(body):
            if not (lo <= c.start() < pos):
                outside[int(c.group(1))] = True
        for m in notes:
            n = int(m.group(1))
            if n not in calls or n in outside:
                continue
            nid, rid = f"tn-p{pi}-t{t}-{n}", f"tnref-p{pi}-t{t}-{n}"
            s = m.start(1)
            open_ = body.rfind("<p", 0, s)
            head = re.match(r"<p[^>]*>\s*<sup>\s*\d{1,3}\s*</sup>", body[open_:])
            edits.append((open_, open_ + head.end(),
                          f'<p id="{nid}"><sup><a href="#{rid}">{n}</a></sup>'))
            for j, c in enumerate(calls[n]):
                id_attr = f' id="{rid}"' if j == 0 else ""
                edits.append((c.start(), c.end(),
                              f'<sup><a epub:type="noteref"{id_attr} '
                              f'href="#{nid}">{n}</a></sup>'))
                claimed.append((c.start(), c.end()))
    for a, z, new in sorted(edits, reverse=True):
        body = body[:a] + new + body[z:]
    return body, len(claimed)


def _table_notes_overleaf(bodies: list[str]) -> int:
    """Link a table's notes that the page turn carried to the next page.

    The table and any notes under it must end its page; the next page opens
    with the notes, or with the table's continuation and then the notes,
    climbing on from the first page's. As on one page, a note is linked
    where the table calls it and its number is raised nowhere else on
    either page; at least two must be (or the only one)."""
    linked = 0
    for i in range(len(bodies) - 1):
        body, nxt = bodies[i], bodies[i + 1]
        tables = list(_TABLE.finditer(body))
        if not tables:
            continue
        tm = tables[-1]
        pos, k = tm.end(), 0
        while True:
            m = TABLE_NOTE.match(body, pos)
            if not m or int(m.group(1)) != k + 1:
                break
            k, pos = k + 1, m.end()
        if body[pos:].strip():
            continue                     # the page goes on past the table
        # the head of the next page: perhaps the table's title and its
        # continuation, then the notes
        at = len(nxt) - len(nxt.lstrip())
        cont = None
        title = re.match(r"\s*<p[^>]*>(?:(?!<p[\s>]).)*?</p>\s*(?=<table\b)", nxt[at:], re.S)
        if title and len(_strip_tags(title.group(0)).split()) <= TITLE_WORDS:
            at += title.end()
        cont = _TABLE.match(nxt, at)
        if cont:
            # Only the same table going on: its title says so, or repeats
            # the first page's, or it has none and the same columns.
            here = re.search(r"<p[^>]*>(?:(?!<p[\s>]).)*</p>\s*$",
                             body[max(0, tm.start() - 600):tm.start()], re.S)
            letters = lambda t: re.sub(r"[^a-z0-9]", "", _strip_tags(t).lower())
            cols = lambda t: max((len(re.findall(r"<t[dh]\b", r))
                                  for r in re.findall(r"<tr\b.*?</tr>", t, re.S)),
                                 default=0)
            if title:
                said, was = letters(title.group(0)), letters(here.group(0)) if here else ""
                going_on = "contin" in said or (was and (said.startswith(was[:20])
                                                         or was.startswith(said[:20])))
            else:
                going_on = cols(cont.group(0)) == cols(tm.group(0))
            if not going_on:
                continue
            at = cont.end()
        elif title:
            at -= title.end()
        notes, npos = [], at
        while True:
            m = TABLE_NOTE.match(nxt, npos)
            if not m or int(m.group(1)) != k + len(notes) + 1:
                break
            notes.append(m)
            npos = m.end()
        if not notes:
            continue
        lo = tm.start()
        before = re.search(r"<p[^>]*>(?:(?!<p[\s>]).)*</p>\s*$", body[max(0, lo - 600):lo], re.S)
        if before is not None and len(_strip_tags(before.group(0)).split()) <= TITLE_WORDS \
                and not TABLE_NOTE.match(before.group(0)):
            lo -= len(before.group(0))
        spans = [(body, lo, tm.end())] + ([(nxt, cont.start(), cont.end())] if cont else [])
        calls: dict[int, list] = {}
        for page_no, (text, a, z) in zip((i, i + 1), spans):
            for c in _CELL_CALL.finditer(text, a, z):
                calls.setdefault(int(c.group(1)), []).append((page_no, c))
        nums = [int(m.group(1)) for m in notes]
        outside = set()
        for c in _CELL_CALL.finditer(body):
            if not lo <= c.start() < tm.end():
                outside.add(int(c.group(1)))
        for c in _CELL_CALL.finditer(nxt):
            if not ((cont and cont.start() <= c.start() < cont.end())
                    or at <= c.start() < npos):
                outside.add(int(c.group(1)))
        called = [n for n in nums if n in calls and n not in outside]
        if len(called) < min(2, len(nums)):
            continue
        edits = {i: [], i + 1: []}
        for m in notes:
            n = int(m.group(1))
            if n not in called:
                continue
            nid, rid = f"tn-p{i + 1}-o-{n}", f"tnref-p{i}-o-{n}"
            open_ = nxt.rfind("<p", 0, m.start(1))
            head = re.match(r"<p[^>]*>\s*<sup>\s*\d{1,3}\s*</sup>", nxt[open_:])
            first_page = calls[n][0][0]
            edits[i + 1].append((open_, open_ + head.end(),
                                 f'<p id="{nid}"><sup><a href="page_{first_page:04d}.xhtml#{rid}">'
                                 f'{n}</a></sup>'))
            for j, (page_no, c) in enumerate(calls[n]):
                id_attr = f' id="{rid}"' if j == 0 else ""
                edits[page_no].append((c.start(), c.end(),
                                       f'<sup><a epub:type="noteref"{id_attr} '
                                       f'href="page_{i + 1:04d}.xhtml#{nid}">{n}</a></sup>'))
                linked += 1
        for page_no, page_edits in edits.items():
            text = bodies[page_no]
            for a, z, new in sorted(page_edits, reverse=True):
                text = text[:a] + new + text[z:]
            bodies[page_no] = text
    return linked


# A foot out of place (above the rule, mid-page): a paragraph opening with a
# raised number is a foot wherever it stands, and pairs when that number is
# raised exactly once elsewhere on the page.
_LEAD_FOOT = re.compile(r"<p([^>]*)>(\s*)<sup>\s*(\d{1,3})\s*</sup>(?=\s*\S)")
_BARE_CALL = re.compile(r"<sup>\s*(\d{1,3})\s*</sup>")


def _scattered_feet(body: str, pi: int, before: "int | None" = None
                    ) -> "tuple[str, int]":
    """Pair the feet a page holds out of place with their calls. Under a
    rule the shape tests decide (a rule is not always a footnote rule), so
    on a page that has one, `before` limits this to feet standing above it."""
    feet: dict[int, list] = {}
    for m in _LEAD_FOOT.finditer(body):
        if before is not None and m.start() >= before:
            continue
        if "id=" not in m.group(1):
            feet.setdefault(int(m.group(3)), []).append(m)
    if not feet:
        return body, 0
    starts = {m.end() - len(m.group(0)) + m.group(0).find("<sup>")
              for ms in feet.values() for m in ms}
    calls: dict[int, list] = {}
    tables = [(t.start(), t.end()) for t in _TABLE.finditer(body)]
    in_table: dict[int, list] = {}      # number -> the tables raising it
    for m in _BARE_CALL.finditer(body):
        if m.start() not in starts:
            for a, z in tables:
                if a <= m.start() < z:
                    in_table.setdefault(int(m.group(1)), []).append((a, z))
            calls.setdefault(int(m.group(1)), []).append(m)

    def under_its_table(n, foot) -> bool:
        """A table's call pairs only with a foot set under that table, with
        no other table between."""
        for a, z in in_table[n]:
            if z <= foot.start() and not any(z <= a2 < foot.start()
                                             for a2, _ in tables):
                return True
        return False
    edits = []
    for n, fs in feet.items():
        if n in in_table and not (len(fs) == 1 and under_its_table(n, fs[0])):
            continue
        cs = calls.get(n, [])
        if len(fs) != 1 or len(cs) != 1:
            continue
        f, c = fs[0], cs[0]
        fid, rid = f"fn-p{pi}-n{n}", f"fnref-p{pi}-n{n}"
        edits.append((f.start(), f.end(), f'<p{f.group(1)} id="{fid}">{f.group(2)}'
                      f'<sup><a href="#{rid}">{n}</a></sup>'))
        edits.append((c.start(), c.end(), f'<sup><a epub:type="noteref" id="{rid}" '
                      f'href="#{fid}">{n}</a></sup>'))
    for a, z, new in sorted(edits, reverse=True):
        body = body[:a] + new + body[z:]
    return body, len(edits) // 2


def link_footnotes(bodies: list[str], allow_numbered: bool = False,
                   foot_labelled: "list | None" = None) -> dict:
    """
    Same-page footnotes, bound where the page itself settles the match.

    The page is the scope, under a rule (the recogniser's <hr/>): a symbol
    is linked when it appears exactly once above the rule and once below.

    Numbered feet follow the same rule, with a marker only a bare <sup> and
    the block under the rule shaped like feet. They are linked only when
    `allow_numbered`: the caller, seeing the whole book, says no endnotes
    section claims its numbers; otherwise a same-page pass would take
    endnote calls for footnotes. An unlinked marker is the page as printed,
    so err that way.

    `foot_labelled` (see footnote_share) lets the layout's own word stand
    for the shape where a note runs to unnumbered paragraphs.
    """
    stats = {"linked": 0, "numbered": 0, "skipped": 0, "ruleless": 0,
             "table": 0}
    overleaf = _table_notes_overleaf(bodies)
    stats["linked"] += overleaf
    stats["table"] += overleaf
    for pi, body in enumerate(bodies):
        body, tn = _table_notes(body, pi)
        if tn:
            bodies[pi] = body
            stats["linked"] += tn
            stats["table"] += tn
        rule = "<hr/>"
        labelled_page = bool(foot_labelled) and pi < len(foot_labelled) \
            and foot_labelled[pi] >= FOOT_LABELLED
        before = bodies[pi - 1] if pi else ""

        def feet_under(part: str) -> bool:
            cut = _carried_over_tail(part, before, labelled_page)
            return _looks_like_foot_block(part[cut:] if cut else part)
        if rule in body:
            above, below = body.split(rule, 1)
            # A carried note's end may sit above a rule of its own, with the
            # page's feet under a second: divide at the last rule then.
            last = body.rfind(rule)
            if last != body.find(rule) and not feet_under(below) \
                    and feet_under(body[last + len(rule):]):
                above, below = body[:last], body[last + len(rule):]
        else:
            # No rule: only numbered feet, found by the page's shape.
            cut = (_foot_block_without_a_rule(body)
                   or _bare_feet_without_a_rule(body)) if allow_numbered else 0
            if not cut:
                if allow_numbered:
                    body, k = _scattered_feet(body, pi)
                    if k:
                        bodies[pi] = body
                        stats["linked"] += k
                        stats["numbered"] += k
                        stats["scattered"] = stats.get("scattered", 0) + k
                continue
            above, below, rule = body[:cut], body[cut:], ""
            stats["ruleless"] += 1
        for k, sym in enumerate(FOOTNOTE_SYMBOLS):
            foot = list(re.finditer(rf"<p>\s*({sym})(?![*†‡])\s*", below))
            mark = list(re.finditer(rf"(?<=[^\s*])({sym})(?![*†‡])", above))
            if len(foot) != 1 or len(mark) != 1:
                if foot or mark:
                    stats["skipped"] += 1
                continue
            fid = f"fn-p{pi}-{k}"
            rid = f"fnref-p{pi}-{k}"
            m, f = mark[0], foot[0]
            below = (below[:f.start()]
                     + f'<p id="{fid}"><a href="#{rid}">{f.group(1)}</a> '
                     + below[f.end():])
            above = (above[:m.start()]
                     + f'<sup><a epub:type="noteref" id="{rid}" href="#{fid}">'
                     + f'{m.group(1)}</a></sup>'
                     + above[m.end():])
            stats["linked"] += 1

        # numbered footnotes, after the symbols: a linked marker is no longer
        # a bare <sup>, so it cannot be claimed twice
        tail = ""
        if allow_numbered and not _looks_like_foot_block(below):
            cut = _carried_over_tail(below, before, labelled_page)
            if cut:
                tail, below = below[:cut], below[cut:]
                stats["carried"] = stats.get("carried", 0) + 1
        labelled = bool(foot_labelled) and pi < len(foot_labelled) \
            and foot_labelled[pi] >= FOOT_LABELLED \
            and _opens_with_a_foot(below)
        answered = bool(rule) and allow_numbered and _answered_feet(above, below)
        if allow_numbered and (_looks_like_foot_block(below) or labelled
                               or answered):
            mark_by_n: dict[int, list] = {}
            for m in re.finditer(r"<sup>\s*(\d{1,3})\s*</sup>", above):
                mark_by_n.setdefault(int(m.group(1)), []).append(m)
            foot_by_n: dict[int, list] = {}
            for m in FOOT_ENTRY.finditer(below):
                foot_by_n.setdefault(int(m.group(2)), []).append(m)
            both = sorted(set(mark_by_n) & set(foot_by_n))
            usable = [n for n in both
                      if len(mark_by_n[n]) == 1 and len(foot_by_n[n]) == 1]
            stats["skipped"] += len(both) - len(usable)
            # rewrite from the end of each half so earlier offsets stay valid
            for n in sorted(usable, key=lambda n: foot_by_n[n][0].start(),
                            reverse=True):
                f = foot_by_n[n][0]
                # The entry keeps the dress it was printed in: a superscript
                # stays one, and "1)" or a bare "1" gains no full stop.
                mark = re.match(r"<(p|li)\b([^>]*)>\s*(<sup>)?\s*\d{1,3}([.)]?)",
                                f.group(0))
                num = f'<a href="#fnref-p{pi}-n{n}">{n}{mark.group(4)}</a>'
                # a list item keeps its own attributes: they are its list's
                keep = mark.group(2) if mark.group(1) == "li" else ""
                below = (below[:f.start()]
                         + f'<{mark.group(1)}{keep} id="fn-p{pi}-n{n}">'
                         + (f"<sup>{num}</sup> " if mark.group(3) else f"{num} ")
                         + below[f.end():])
            for n in sorted(usable, key=lambda n: mark_by_n[n][0].start(),
                            reverse=True):
                m = mark_by_n[n][0]
                above = (above[:m.start()]
                         + f'<sup><a epub:type="noteref" id="fnref-p{pi}-n{n}" '
                         + f'href="#fn-p{pi}-n{n}">{n}</a></sup>'
                         + above[m.end():])
            stats["linked"] += len(usable)
            stats["numbered"] += len(usable)

        bodies[pi] = above + rule + tail + below
        if allow_numbered:
            bodies[pi], k = _scattered_feet(
                bodies[pi], pi, before=len(above) if rule else None)
            if k:
                stats["linked"] += k
                stats["numbered"] += k
                stats["scattered"] = stats.get("scattered", 0) + k
    return stats


def _best_body_groups(bodies, notes_start, n_notes):
    """The body's chapters, read the way the notes section says there are.

    Eager and cautious splits each fail on some books, so several readings
    are offered and the one whose group count is closest to the notes' wins;
    on a tie, the one leaving fewest markers outside any group.
    """
    best = None
    # The readings without a headless chapter come first and keep any tie.
    for headless in (False, True):
        for climbed in (1, 3):
            raw = find_body_marker_groups(bodies, notes_start, climbed,
                                          headless)
            for smallest in (1, 2):
                # Whether one-marker groups are chapters or stray numerals is
                # left to the notes section too.
                groups = [g for g in raw if len(g) >= smallest]
                rank = (abs(len(groups) - n_notes),
                        -sum(len(g) for g in groups))
                if best is None or rank < best[0]:
                    best = (rank, groups)
    return best[1]


def _fit_groups(body_groups, note_groups):
    """The one way these two lists of groups line up, or None.

    The counts differ when one side misses a boundary (a one-note chapter
    absorbed into its neighbour), at the front or the end. Every contiguous
    fit is offered to the agreement test: the tail trim first, kept if it
    passes; otherwise a fit is taken only if it alone passes.
    """
    k = min(len(body_groups), len(note_groups))
    body_longer = len(body_groups) > len(note_groups)
    longer = body_groups if body_longer else note_groups

    def paired(off):
        win = longer[off:off + k]
        if body_longer:
            return win, note_groups
        # The body lost a group: its markers lead the first remaining group
        # as repeated 1s, and are left plain.
        bg = list(body_groups)
        if off and bg:
            bg[0] = bg[0][_leading_repeats(bg[0]):]
        return bg, win

    if _paired_groups_agree(*paired(0), min_judged=2):
        return paired(0)
    rest = [paired(off) for off in range(1, len(longer) - k + 1)
            if _paired_groups_agree(*paired(off), min_judged=2)]
    return rest[0] if len(rest) == 1 else None


def _leading_repeats(group) -> int:
    """Where a body group's own numbering starts, past a leading run of 1s
    absorbed from a one-note chapter. A later 1 is a re-citation."""
    k = 0
    while k + 1 < len(group) and group[k][1] == 1 and group[k + 1][1] == 1:
        k += 1
    return k


def _paired_groups_agree(body_groups, note_groups, min_judged: int = 4) -> bool:
    """
    Do these pairings look like the same chapters, or like a shifted list?

    A chapter's highest marker and its group's highest note should meet; a
    shift lets every marker find some note, so only this shows it. Loose per
    pair, strict in aggregate, and silent under `min_judged` pairs.
    """
    agree = judged = 0
    for bg, ng in zip(body_groups, note_groups):
        if not bg or not ng:
            continue
        judged += 1
        b_top = max(n for _, n, _ in bg)
        n_top = max(n for _, n, _ in ng)
        if abs(b_top - n_top) <= max(2, 0.25 * max(b_top, n_top)):
            agree += 1
    if judged < min_judged:
        return True                    # too little to tell; other rules apply
    return agree >= 0.75 * judged


# A raised figure on an italic title, capitals or a Roman numeral may be an
# edition or volume (SIG³, IG II²). It is taken as one only where it does not
# continue its chapter's climbing calls, or where that title was shown to
# carry that edition elsewhere in the book.
_EDITION_MARK = re.compile(
    r"(?:<i>([^<]{1,40})</i>|(?<![A-Za-z])([A-Z]{2,}))?"
    r"(?:\s*(?<![A-Za-z])([IVXL]{1,6}))?$")


def _title_under(body: str, pos: int) -> "str | None":
    """The title, abbreviation or volume the raised figure at `pos` stands
    directly on, or None where it stands on anything else."""
    m = _EDITION_MARK.search(body[max(0, pos - 60):pos])
    if not m or not any(m.groups()):
        return None
    return " ".join(g.strip() for g in m.groups() if g)


def _titles_with_editions(bodies: list[str], body_groups: list,
                          note_groups: list) -> set:
    """(title, figure) pairs the order of the calls shows to be editions:
    met somewhere on that title at or below the highest call its chapter
    had made."""
    shown: set = set()
    for bg, ng in zip(body_groups, note_groups):
        answered = {n for (_, n, _) in ng}
        top = 0
        for (pi, n, pos) in bg:
            if n not in answered:
                continue
            title = _title_under(bodies[pi], pos)
            if title is not None and n <= top:
                shown.add((title, n))
                continue
            top = max(top, n)
    return shown


def _an_editions_number(body: str, pos: int, n: int, top: int,
                        editions: set = frozenset()) -> bool:
    """Whether the raised figure at `pos` is an edition's or a volume's and
    not a call: it stands on a title, and either is no higher than the
    highest call its chapter has made so far or is that title's edition
    elsewhere in the book (`editions`, from _titles_with_editions)."""
    title = _title_under(body, pos)
    return title is not None and (n <= top or (title, n) in editions)


def link_notes(bodies: list[str], dropped: set[int],
               chapter_starts: "list[tuple[int, int]] | None" = None) -> dict:
    """
    Bind prose markers to their endnotes, both ways, where the binding is sure.

    A marker is linked only when its chapter scope is settled and exactly one
    note answers its number there: a wrong link is worse than none. Groups
    that cannot be aligned go unlinked and are reported.
    """
    stats = {"linked": 0, "unlinked": 0, "groups": 0, "misaligned": False}
    notes_start, note_groups = parse_notes_section(bodies)
    titled = False
    if notes_start >= 0 and not note_groups:
        # No known group head: take any heading over an entry 1, on strict
        # terms below (as many groups as the body, every pair agreeing).
        notes_start, note_groups = parse_notes_section(bodies, title_heads=True)
        titled = bool(note_groups)
    if notes_start < 0 or not note_groups:
        return stats
    group_numbers = getattr(parse_notes_section, "last_group_numbers", [])
    if chapter_starts and group_numbers and all(n is not None for n in group_numbers):
        # groups name their chapters outright, and the contents told us where
        # each chapter begins: a marker's page places it, no reset-guessing
        markers = []
        for i in range(max(0, notes_start)):
            for m in BODY_MARKER.finditer(bodies[i]):
                markers.append((i, int(m.group(1)), m.start()))
        def chapter_of(page):
            c = None
            for no, start_pg in chapter_starts:
                if start_pg <= page:
                    c = no
            return c
        by_no = {no: [] for no in group_numbers}
        for (pi, n, pos) in markers:
            c = chapter_of(pi)
            if c in by_no:
                by_no[c].append((pi, n, pos))
        body_groups = [by_no[no] for no in group_numbers]
    else:
        body_groups = _best_body_groups(bodies, notes_start, len(note_groups))
    if titled and (len(body_groups) != len(note_groups)
                   or not all(_paired_groups_agree([bg], [ng], min_judged=1)
                              for bg, ng in zip(body_groups, note_groups))):
        stats["misaligned"] = True
        return stats
    if len(body_groups) != len(note_groups):
        if abs(len(body_groups) - len(note_groups)) > 2:
            stats["misaligned"] = True
            return stats
        stats["misaligned"] = True
        fit = _fit_groups(body_groups, note_groups)
        if fit is None:
            return stats
        body_groups, note_groups = fit

    # A group missing from the front shifts every pair, yet every marker
    # still finds a note; check the pairs agree first.
    if not _paired_groups_agree(body_groups, note_groups,
                                min_judged=2 if stats["misaligned"] else 4):
        stats["misaligned"] = True
        return stats

    editions = _titles_with_editions(bodies, body_groups, note_groups)
    # rewrite from the last page backward so match offsets stay valid
    edits: dict[int, list[tuple[int, int, str]]] = {}
    for g, (bg, ng) in enumerate(zip(body_groups, note_groups)):
        stats["groups"] += 1
        notes_by_n: dict[int, tuple[int, int]] = {}
        for (pi, n, pos) in ng:
            notes_by_n.setdefault(n, (pi, pos))
        seen_backref: set[int] = set()
        top = 0                 # the highest call this chapter has made
        for (pi, n, pos) in bg:
            target = notes_by_n.get(n)
            if target is None or pi in dropped:
                stats["unlinked"] += 1
                continue
            if _an_editions_number(bodies[pi], pos, n, top, editions):
                stats["unlinked"] += 1
                continue
            top = max(top, n)
            tpi, tpos = target
            m = BODY_MARKER.match(bodies[pi][pos:])
            ref_id = f"ref-g{g}-{n}"
            note_id = f"note-g{g}-{n}"
            # Every marker links forward; only the first carries the id the
            # note's backlink answers (ids must be unique).
            first = n not in seen_backref
            if first:
                # The entry must anchor the id before the marker may point at
                # it, or the href is broken.
                anchored = _entry_anchor(bodies[tpi][tpos:], note_id,
                                         f"page_{pi:04d}.xhtml#{ref_id}", n)
                if anchored is None:
                    stats["unlinked"] += 1
                    continue
                span, back = anchored
                edits.setdefault(tpi, []).append((tpos, tpos + span, back))
                seen_backref.add(n)
            id_attr = f' id="{ref_id}"' if first else ""
            new = (f'<sup><a epub:type="noteref"{id_attr} '
                   f'href="page_{tpi:04d}.xhtml#{note_id}">{n}</a></sup>')
            edits.setdefault(pi, []).append((pos, pos + m.end(), new))
            stats["linked"] += 1
    for pi, page_edits in edits.items():
        b = bodies[pi]
        for a, z, new in sorted(page_edits, reverse=True):
            b = b[:a] + new + b[z:]
        bodies[pi] = b
    return stats
