"""Typography restored on a built page: directional quotes, the C1 control
characters a PDF's text layer leaves where a font had them, the text a
link's unclosed address swallowed, and the census of characters that
usually mean the recogniser stumbled.
"""
from __future__ import annotations

import html
import os
import re
import unicodedata
from collections import Counter
from .markup import _strip_tags


# ── typography restoration ───────────────────────────────────────────────────

# Words that open with an eliding apostrophe, not a quote: "'tis", "'90s".
_ELISIONS = re.compile(r"(?:tis|twas|twere|em|cause|til|till|round|bout|"
                       r"neath|gainst|\d0s?)\b", re.I)


def _requote(text: str, before: str = " ") -> str:
    """Directional quotes for one run of plain text: a quote after space or
    an opening bracket opens, any other closes.

    `before` is the text the run follows, so a run starting after an inline
    tag carries on from the words before it (<i>Guardian</i>'s).
    """
    out = []
    for i, ch in enumerate(text):
        prev = out[-1] if out else (before[-1:] or " ")
        if ch == '"':
            out.append("“" if prev in " \t\n(—–[{‘“"
                       else "”")
        elif ch == "'":
            nxt = text[i + 1] if i + 1 < len(text) else " "
            if prev.isalnum():
                out.append("’")           # contraction or possessive
            elif _ELISIONS.match(text[i + 1:]):
                out.append("’")           # elision keeps the apostrophe
            elif prev in " \t\n(—–[{“" and (nxt.isalnum()
                                                          or nxt in "“\""):
                out.append("‘")
            else:
                out.append("’")
        else:
            out.append(ch)
    return "".join(out)


# A tag, its quoted attribute values allowed to hold ">".
_TAG_SPLIT = re.compile(r"""(<(?:[^>"']|"[^"]*"|'[^']*')*>)""")

# Tags that end a run of text: a quote after one starts afresh. Other tags
# sit inside a sentence and the text goes on through them.
_BREAKS_TEXT = re.compile(r"</?(?:p|div|h[1-6]|li|ol|ul|td|th|tr|table|br|hr|"
                          r"blockquote|figure|figcaption|section|dd|dt|dl)\b",
                          re.I)


def normalize_typography(bodies: list[str],
                         page_paths: "list[str] | None" = None) -> dict:
    """Restore quote direction and collapse double spaces on OCR-only pages.

    Deliberately left alone: spaced ellipses, hyphens that might be dashes,
    letters, text inside tags, and born-digital pages, whose punctuation is
    the publisher's own.
    """
    stats = {"quotes": 0, "spaces": 0, "native_skipped": 0}
    for i, body in enumerate(bodies):
        if page_paths is not None and i < len(page_paths) \
                and os.path.exists(page_paths[i] + ".native"):
            stats["native_skipped"] += 1
            continue
        parts = _TAG_SPLIT.split(body)
        before = " "
        for j, part in enumerate(parts):
            if part.startswith("<"):
                if _BREAKS_TEXT.match(part):
                    before = " "
                continue
            n_q = part.count('"') + part.count("'")
            if n_q:
                part = _requote(part, before)
                stats["quotes"] += n_q
            collapsed = re.sub(r"(?<=\S)  +(?=\S)", " ", part)
            if collapsed != part:
                stats["spaces"] += 1
                part = collapsed
            parts[j] = part
            if part:
                before = part
        bodies[i] = "".join(parts)
    return stats


def _c1_repair_table() -> dict:
    """Where each C1 control character came from, read back through cp1252."""
    table = {}
    for c in range(0x80, 0xA0):
        try:
            table[chr(c)] = bytes([c]).decode("cp1252")
        except UnicodeDecodeError:
            pass          # 0x81 0x8D 0x8F 0x90 0x9D are unassigned there
    return table


C1_REPAIR = _c1_repair_table()


# A link address the recogniser never closed with a quote: the HTML parser
# takes everything up to the next quote for the address, swallowing text and
# leaving attributes named "04" or "2016", which is not valid XML.
_XML_NAME = re.compile(r"[A-Za-z_][\w.\-]*(?::[A-Za-z_][\w.\-]*)?$")
# (attribute names here may be anything, "<" included)
_A_TAG = re.compile(r"<a\b((?:\s+[^\s=>/]+(?:=\"[^\"<>]*\")?)*)\s*(/?)>")
_AN_ATTR = re.compile(r"([^\s=>/]+)(?:=\"([^\"<>]*)\")?")
_KEPT_IN_AN_ADDRESS = re.compile(r"&lt;(/?(?:i|b|em|strong|sup|sub))&gt;")


def _swallowed(attrs: str) -> "tuple[str, bool] | None":
    """(the address and the text it swallowed, as markup; whether the tag is
    invalid XML), or None for a sound link. Spaces in an address are not a
    sign: printers break long addresses over lines."""
    pairs = _AN_ATTR.findall(attrs)
    href = next((v for k, v in pairs if k == "href"), None)
    if href is None:
        return None
    said = html.unescape(href)
    broken = not all(_XML_NAME.match(k) for k, _ in pairs)
    if not broken and "<" not in said:
        return None
    # drop the opening of the next tag the address ran into
    said = re.sub(r"<[A-Za-z][^<>]*$", "", said)
    said = _KEPT_IN_AN_ADDRESS.sub(r"<\1>", html.escape(
        re.sub(r"</?(?!(?:i|b|em|strong|sup|sub)\b)[A-Za-z][^<>]*>", " ",
               said), quote=False))
    for tag in ("i", "b", "em", "strong", "sup", "sub"):
        if said.count(f"<{tag}>") != said.count(f"</{tag}>"):
            said = re.sub(rf"</?{tag}>", "", said)
    return said.strip(), broken


def mend_swallowed_links(bodies: list) -> int:
    """Unlink a link whose unclosed address swallowed text, printing the
    address and that text unless the link's own words already hold them.
    Returns how many were mended."""
    words = lambda t: re.findall(r"\w+", html.unescape(_strip_tags(t)).lower())
    n = 0
    for i, body in enumerate(bodies):
        if "<a" not in body:
            continue
        out, pos = [], 0
        for m in _A_TAG.finditer(body):
            if m.start() < pos:
                continue
            got = _swallowed(m.group(1))
            if got is None:
                continue
            said, broken = got
            end = -1 if m.group(2) else body.find("</a>", m.end())
            held = body[m.end():end] if end >= 0 else ""
            took = words(said.split(None, 1)[1]) if " " in said else []
            shown = set(words(held))
            told = bool(took) and sum(w in shown for w in took) >= 0.8 * len(took)
            # the link is inside a paragraph already: drop block wrappers
            held = re.sub(r"</?(?:p|div)\b[^<>]*>", " ", held)
            out.append(body[pos:m.start()]
                       + (held if told else (said + " " + held).strip()))
            pos = end + len("</a>") if end >= 0 else m.end()
            n += 1
        if pos:
            bodies[i] = "".join(out) + body[pos:]
    return n


# A link covering only the first part of its address, the rest following as
# plain text (an address broken over a line). Where the link text and the
# run against it spell the address, the link is closed after the run.
_SHORT_LINK = re.compile(r'<a href="([^"]+)">([^<]+)</a>([^\s<]+)')
_TRAILING = ".,;:’”'\")]"


def close_short_links(bodies: list[str]) -> int:
    n = 0
    for i, body in enumerate(bodies):
        if "</a>" not in body:
            continue

        def mend(m):
            nonlocal n
            href, text, rest = m.group(1), m.group(2), m.group(3)
            core = rest.rstrip(_TRAILING)
            # a closing bracket the address itself holds stays with it
            while len(core) < len(rest) and rest[len(core)] == ")" \
                    and core.count("(") > core.count(")"):
                core += ")"
            whole = html.unescape(text + core)
            target = html.unescape(href)
            if not core or not re.search(r"[/.=]", whole) or not (
                    target == whole or target.endswith("//" + whole)
                    or target.endswith(whole) and len(whole) > 12):
                return m.group(0)
            n += 1
            return f'<a href="{href}">{text}{core}</a>{rest[len(core):]}'

        bodies[i] = _SHORT_LINK.sub(mend, body)
    return n


def repair_c1_controls(bodies: list[str]) -> int:
    """Read C1 control characters back through cp1252: WinAnsi punctuation
    a text layer decoded as Latin-1.

    Punctuation is always restored. Anything else is restored only where the
    book prints that character intact elsewhere: a C1 byte can also index a
    symbol font, where cp1252's reading is wrong.
    """
    seen = set()
    for body in bodies:
        seen.update(body)
    repair = {ch: tgt for ch, tgt in C1_REPAIR.items()
              if unicodedata.category(tgt).startswith("P") or tgt in seen}
    n = 0
    for i, body in enumerate(bodies):
        if not any(0x80 <= ord(ch) <= 0x9F for ch in body):
            continue
        out = []
        for ch in body:
            rep = repair.get(ch)
            out.append(rep if rep is not None else ch)
            n += rep is not None
        bodies[i] = "".join(out)
    return n


def unusual_characters(bodies: list[str]) -> "list[tuple[str, int]]":
    """Characters that usually mean the recogniser stumbled, with counts.
    Reported for a human; nothing is changed on this evidence."""
    sus = Counter()
    for body in bodies:
        text = re.sub(r"<[^>]+>", "", body)
        for ch in text:
            o = ord(ch)
            if ch in "¬¦§¤°^~`|\\" or 0x2500 <= o <= 0x257F \
                    or ch == "�" or 0x0080 <= o <= 0x009F:
                sus[ch] += 1
    return sus.most_common(8)


PAGE_HYPHEN = re.compile(r"([A-Za-z]+)-((?:\s*</[^>]+>)*\s*)$")


PAGE_CONT = re.compile(r"^((?:\s*<[^>]+>)*\s*)([a-z][A-Za-z'’]*[.,;:!?'’\"]*)")


def join_page_break_hyphens(bodies: list, dropped: "set[int]") -> dict:
    """Join a word hyphenated across a page turn, when the next page opens
    lowercase and the joined form is a word (dictionary or this book's).

    Surya rejoins hyphenation only within a page. A compound (self- |
    control) fails the word test and keeps its hyphen; headings and
    capitalised continuations are left alone."""
    from .adjudicate import _is_word, fold_word
    kept = [i for i in range(len(bodies)) if i not in dropped]
    # build the vocabulary only if some page ends mid-word

    if not any(PAGE_HYPHEN.search(bodies[i]) for i in kept):
        return {"joined": 0, "refused": 0}
    vocab = set()
    for b in bodies:
        for w in re.findall(r"[A-Za-z][A-Za-z'’]*", _strip_tags(b)):
            vocab.add(fold_word(w))
    joined = refused = 0
    for a, b in zip(kept, kept[1:]):
        m = PAGE_HYPHEN.search(bodies[a])
        if not m:
            continue
        c = PAGE_CONT.match(bodies[b])
        if not c or re.search(r"<(h\d|figure)", c.group(1)):
            continue
        frag = c.group(2)
        word2 = re.match(r"[a-zA-Z'’]+", frag).group(0)
        f = fold_word(m.group(1) + word2)
        if not (_is_word(f) or f in vocab):
            refused += 1
            continue
        bodies[a] = bodies[a][:m.start()] + m.group(1) + frag + m.group(2)
        bodies[b] = c.group(1) + bodies[b][c.end():].lstrip()
        joined += 1
    return {"joined": joined, "refused": refused}
