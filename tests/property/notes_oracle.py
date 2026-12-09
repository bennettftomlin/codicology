"""Checks shared by the note-linker properties, written without the linker's own patterns."""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET

EPUB_NS = "http://www.idpf.org/2007/ops"
SYMBOLS = ("**", "*", "†", "‡")

_NOTEREF = re.compile(r'<a epub:type="noteref"([^>]*)>([^<]*)</a>')
_ID = re.compile(r'\bid="([^"]+)"')
_HREF = re.compile(r'\bhref="([^"]+)"')


def parses(page: str) -> bool:
    try:
        ET.fromstring(f'<div xmlns:epub="{EPUB_NS}">{page}</div>')
    except ET.ParseError:
        return False
    return True


def unlinked(page: str) -> str:
    page = re.sub(r'<sup><a epub:type="noteref"[^>]*>(\*\*|\*|†|‡)</a></sup>',
                  r"\1", page)
    page = re.sub(r"<a\b[^>]*>|</a>", "", page)
    page = re.sub(r'\s+id="(?:fn|fnref|tn|tnref|note|ref)-[^"]*"', "", page)
    return re.sub(r"\s+", "", page)


def bare(page: str) -> str:
    return re.sub(r"\s+", "", page)


def text_chars(page: str) -> str:
    return "".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def page_of(href: str, here: int) -> "tuple[int, str]":
    if href.startswith("#"):
        return here, href[1:]
    m = re.fullmatch(r"page_(\d{4})\.xhtml#(.+)", href)
    assert m, f"unexpected href shape {href!r}"
    return int(m.group(1)), m.group(2)


def check_links(pages: "list[str]") -> None:
    seen: dict = {}
    for i, p in enumerate(pages):
        for ident in _ID.findall(p):
            assert ident not in seen, \
                f"id {ident!r} on page {i} already on page {seen[ident]}"
            seen[ident] = i
    for i, p in enumerate(pages):
        for href in _HREF.findall(p):
            if not (href.startswith("#") or href.startswith("page_")):
                continue
            pg, ident = page_of(href, i)
            assert 0 <= pg < len(pages), f"href {href!r} on page {i}: no such page"
            assert f'id="{ident}"' in pages[pg], \
                f"href {href!r} on page {i}: no id {ident!r} on page {pg}"


def shown_at(page: str, ident: str) -> str:
    at = page.index(f'id="{ident}"')
    rest = page[at:]
    rest = rest[rest.index(">") + 1:]
    txt = html.unescape(re.sub(r"<[^>]+>", "", rest[:200])).lstrip()
    m = re.match(r"(\*\*|\*|†|‡|\d{1,3})", txt)
    return m.group(1) if m else ""


def token_after(page: str, ident: str, letter: str = "e") -> "int | None":
    at = page.index(f'id="{ident}"')
    end = re.compile(r"</p>|</li>").search(page, at)
    m = re.compile(rf"\b{letter}(\d+)\b").search(
        page, at, end.start() if end else len(page))
    return int(m.group(1)) if m else None


def noterefs(pages: "list[str]"):
    for i, p in enumerate(pages):
        for m in _NOTEREF.finditer(p):
            href = _HREF.search(m.group(1)).group(1)
            tp, tid = page_of(href, i)
            before = p[:m.start()]
            before = re.sub(r"<sup>\s*$", "", before)
            cm = re.search(r"\bc(\d+)$", before)
            yield i, (int(cm.group(1)) if cm else None), m.group(2), tp, tid


def check_calls_meet_their_entries(pages, call_intent, entry_intent,
                                   tolerate=lambda want, got, i, tp: False):
    for i, uid, shown, tp, tid in noterefs(pages):
        target = shown_at(pages[tp], tid)
        assert target == shown, \
            f"call {shown!r} on page {i} reaches an entry showing {target!r}"
        if uid is None:
            continue
        want = call_intent.get(uid)
        if want is None:
            continue
        got_uid = token_after(pages[tp], tid)
        got = entry_intent.get(got_uid)
        assert got == want or tolerate(want, got, i, tp), (f"call c{uid} ({shown}) on page {i} meant {want}, "
                             f"linked to e{got_uid} = {got}")
