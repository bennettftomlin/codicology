"""The reading half of a build: each page read (from the cache, or by the
recogniser), guarded, its figures taken, and returned as model.Page blocks.
A two-page sheet's sideways page is turned here after a first reading.
"""
from __future__ import annotations

import json
import os
import re
import sys
from PIL import Image
from typing import TYPE_CHECKING, NamedTuple
from . import progress, switches, witness
from .backends import _to_xhtml
from .cache import OCRCache, _pixel_key
from .figures import FIGURE_ENCODERS, _encodable, better_figure, drop_doubled_boxes, encode_figure, figure_has_content, figure_is_a_hand, recover_orphan_artwork, recover_placeholder_figures, recover_vector_artwork, tables_short_of_figures
from .furniture import strip_running_heads
from .guards import LAYER_MIN_WORDS, PHANTOM_CORE_INK, _contradicts_layer, _layer_can_testify, _looks_fabricated, _native_layer_body, _page_core_ink, _page_picture, _reading_agrees, drop_counting_tables, unvouched_reading
from .markup import _strip_tags
from .model import Block, Page, PageItem
from .opinions import mend_equations, mend_tables, typeset_body_size_text_in, vote_scanned_tables
from .pdf_pages import _body_turned

if TYPE_CHECKING:
    from .backends import OCRBackend


def demote_mislabelled_heads(items: "list[PageItem]",
                             page_name: str = "") -> "list[PageItem]":
    """Return items with a mislabelled section heading restored to the body.

    A furniture-labelled notes heading is demoted only when the same page
    carries the section's first numbered entry. Other furniture holding a
    full line of words is only reported: a true running head must stay out.
    """
    has_entry = any(not j.is_furniture and j.html
                    and re.search(r"(?:^|>)\s*1\.\s", j.html)
                    for j in items)
    # A page that already shows a heading has lost nothing. Without this, a
    # notes section's running head is copied into the body on every page
    # where a new chapter's notes open with "1.".
    has_head = any(not j.is_furniture and j.html
                   and (j.label == "SectionHeader"
                        or re.match(r"\s*<h[1-6]", j.html))
                   for j in items)
    out = []
    for it in items:
        if it.is_furniture and it.html:
            t = re.sub(r"\s+", " ", _strip_tags(it.html)).strip()
            if has_entry and not has_head \
                    and re.fullmatch(r"(?:FOOT|END)?NOTES?", t, re.I):
                print(f"    [~] {page_name}: {t!r} was labelled page "
                      f"furniture but names the section beside it — kept "
                      f"in the body")
                out.append(it._replace(is_furniture=False))
                continue
            if len(t) > 60 or len(re.findall(r"[A-Za-z]{2,}", t)) > 8:
                print(f"    [~] {page_name}: furniture label on a full "
                      f"line of text — set aside, unless the book never "
                      f"repeats it: {t[:70]!r}")
        out.append(it)
    return out


# A block closed, and then content that is not a block.
_CLOSED_EARLY = re.compile(
    r"</(?:p|h[1-6]|li|blockquote|figcaption)>\s*"
    r"(?!<(?:p|h[1-6]|li|ul|ol|table|div|figure|blockquote|pre|hr)\b)(?=\S)")


# A fragment that begins with running text rather than a block has text
# outside every block, whatever else it holds (see _wrap_loose_inline).
_OPENS_ON_A_BLOCK = re.compile(
    r"\s*<(?:p|h[1-6]|li|ul|ol|table|div|figure|blockquote|pre|hr|math|img)\b")


def refold_cached_fragments(items: "list[PageItem]") -> "list[PageItem]":
    """Fold loose inline content in fragments that predate the repair.

    The cache stores fragments already converted, so a warm rebuild never
    passes through _to_xhtml; re-running it here is what repairs them.
    """
    out = []
    for it in items:
        if it.html and (_CLOSED_EARLY.search(it.html)
                        or not _OPENS_ON_A_BLOCK.match(it.html)):
            it = it._replace(html=_to_xhtml(it.html))
        out.append(it)
    return out


def route_form_blocks(items: "list[PageItem]") -> "tuple[list, int]":
    """Items with the layout's Form blocks kept out of the body.

    A Form is a document facsimile whose fields would read as prose. Its
    text stays in the PDF text layer; a Form carrying a figure keeps it.
    """
    out, dropped = [], 0
    for it in items:
        if it.label == "Form" and it.figure is None and it.html:
            dropped += 1
            continue
        out.append(it)
    return out, dropped


# A superscript marker orphaned into its own block stands one text line tall
# (fraction of page height); multi-line blocks and display numerals are taller.
MARKER_BLOCK_MAX_H = 0.03


_NOTE_MARK = re.compile(r"\s*(?:<p[^>]*>)?\s*(?:<sup>\s*(\d{1,3})\s*</sup>"
                        r"|(\*\*|\*|†|‡)(?![*†‡]))")


_LIST_FOOT = re.compile(r"<li\b[^>]*>\s*(?:<sup>\s*)?(\d{1,3})[.)]?\s*(?:</sup>\s*|\s+)\S")


def _list_feet(items: "list[PageItem]", i: int) -> bool:
    """Whether item i is the page's feet set as a list: the page's last
    block, a ListGroup whose every item opens with a number, and those
    numbers raised in the prose above it."""
    item = items[i]
    if item.label != "ListGroup" or not item.html or any(
            it.label == "Footnote" for it in items):
        return False
    if any(not it.is_furniture and (it.html or it.figure is not None)
           for it in items[i + 1:]):
        return False
    lis = re.findall(r"<li\b", item.html)
    marks = _LIST_FOOT.findall(item.html)
    if not lis or len(marks) != len(lis) or any("<hr" in (it.html or "") for it in items):
        return False
    # not a list under its own head: a notes chapter, a table's "Notes:"
    before = [it for it in items[:i] if not it.is_furniture and it.html]
    if not before or before[-1].label == "SectionHeader" \
            or _strip_tags(before[-1].html).strip().endswith(":"):
        return False
    # every note's number raised in the page's prose: an endnotes page's
    # notes raise a figure now and then ("SIG³"), never all of the next ones
    prose = " ".join(it.html for it in before if it.label == "Text")
    return all(re.search(rf"<sup>\s*{int(n)}\s*</sup>", prose) for n in marks)


def _table_note(items: "list[PageItem]", i: int) -> bool:
    """Whether item i is one of a table's own notes: a Footnote block in the
    run straight under a table, where prose follows the run or the table
    holds the call of the run's first note."""
    if items[i].label != "Footnote":
        return False
    j = i - 1
    while j >= 0 and (items[j].is_furniture or items[j].label == "Footnote"):
        j -= 1
    if j < 0 or items[j].label != "Table":
        return False
    if any(not it.is_furniture and it.label != "Footnote"
           and (it.html or it.figure is not None) for it in items[i + 1:]):
        return True
    first = items[j + 1]
    while first.is_furniture:
        first = items[items.index(first) + 1]
    m = _NOTE_MARK.match(first.html or "")
    if m is None:
        return False
    table = items[j].html or ""
    if m.group(1):
        return re.search(rf"<sup>\s*{m.group(1)}\s*</sup>", table) is not None
    cells = re.sub(r"<[^>]+>", " ", table)
    return re.search(rf"(?<=[^\s*†‡]){re.escape(m.group(2))}(?![*†‡])", cells) is not None


def reattach_orphan_markers(items: list, furn_numbers: set,
                            seq_state: "dict | None" = None,
                            body_text_in=None) -> tuple:
    """
    Sort a page's standalone digit blocks into markers and phantoms.

    The layout both splits real superscript markers into their own blocks
    and invents tiny blocks over prose that read as a digit; geometry cannot
    tell them apart. The marker sequence can: a real orphan continues the
    inline markers (last + 1) or opens a chapter (a 1 followed by 2). Fits
    are reattached to the preceding prose; misfits are suppressed.

    `body_text_in` (from typeset_body_size_text_in) spares a misfit the PDF
    prints at body size on its own line, such as a page reference.

    Returns (reattached, suppressed).
    """
    if seq_state is None:
        seq_state = {"last": None}
    reattached = suppressed = 0
    inline_positions = []
    for idx, it in enumerate(items):
        if it.html and it.figure is None:
            for m in re.finditer(r"<sup>\s*(\d{1,3})\s*</sup>", it.html):
                inline_positions.append((idx, int(m.group(1))))

    for i, it in enumerate(list(items)):
        if it.figure is not None or not it.html:
            continue
        t = _strip_tags(it.html).strip()
        if not re.fullmatch(r"\d{1,3}", t):
            continue
        if it.box is None or (it.box[3] - it.box[1]) > MARKER_BLOCK_MAX_H:
            continue
        if t in furn_numbers:
            continue
        if body_text_in is not None \
                and re.sub(r"\s+", "", body_text_in(it.box)) == t:
            continue    # printed on its own line at body size: keep it
        val = int(t)
        for idx, n in inline_positions:
            if idx < i:
                seq_state["last"] = n
        nxt_inline = next((n for idx, n in inline_positions if idx > i), None)
        fits = (seq_state["last"] is not None
                and val == seq_state["last"] + 1)             or (val == 1 and nxt_inline == 2)
        prev = next((p for p in reversed(items[:i])
                     if p.html and p.figure is None), None)
        if fits and prev is not None \
                and len(_strip_tags(prev.html).split()) >= 8:
            m = re.search(r"</(p|li|h[1-6]|blockquote)>\s*$", prev.html)
            sup = f"<sup>{t}</sup>"
            nh = (prev.html[:m.start()] + sup + prev.html[m.start():]
                  if m else prev.html + f"<p>{sup}</p>")
            items[items.index(prev)] = prev._replace(html=nh)
            items[i] = it._replace(html="")
            seq_state["last"] = val
            reattached += 1
        else:
            items[i] = it._replace(html="")
            suppressed += 1
    if reattached or suppressed:
        items[:] = [x for x in items if x.html or x.figure is not None]
    # The next page continues from this page's highest marker, not its last:
    # a trailing backward re-citation would otherwise reset the sequence.
    if inline_positions:
        seq_state["last"] = max(n for _, n in inline_positions)
    return reattached, suppressed


class ReadPages(NamedTuple):
    """Everything the reading half of a build hands to the assembly half."""
    bodies: list
    page_figures: list
    figure_data: dict
    n_figures: int
    n_blank_figures: int
    n_label_rules: int
    n_reattached: int
    n_phantoms: int
    n_forms: int
    n_hand_figures: int
    n_doubled: int = 0
    # The same pages before they were joined: their blocks and furniture
    # (model.Page). bodies[i] is pages[i].render().
    pages: "list | None" = None


def _read_pages(page_paths, backend, cache, book, strip_furniture) -> ReadPages:
    """The OCR-reading half of a build. Figures are added to `book` as they
    are met; the rest is returned for the assembly half."""
    from ebooklib import epub
    warmed = False           # the backend has proved it can read
    _read_pages_resiliently.silent.clear()      # a run belongs to one book
    bodies: list[str] = []
    page_figures: list[list[str]] = []  # figure files each page put in the book
    figure_data: dict[str, bytes] = {}  # their bytes, for spotting repeats
    n_figures = 0
    n_blank_figures = 0
    n_hand_figures = 0
    n_label_rules = 0
    n_reattached = 0
    n_phantoms = 0
    n_forms = 0
    n_doubled = 0
    n_unvouched = 0
    marker_seq_state: dict = {"last": None}
    pages: list[Page] = []      # each page before it is joined (model.Page)
    total = len(page_paths)

    nonlocal_page_i = [0]      # the page emit_figure is currently working on

    from concurrent.futures import ThreadPoolExecutor
    encoders = ThreadPoolExecutor(max_workers=FIGURE_ENCODERS)
    encoding: list = []         # (stand-in name, the encoding under way)

    def settle_figures() -> None:
        """Give every figure its file, in the order the pages met them, and
        its real name wherever a page used the stand-in."""
        names = {}
        for k, (stand_in, job) in enumerate(encoding):
            data, ext, mime = job.result()
            name = names[stand_in] = f"images/fig_{k:04d}.{ext}"
            figure_data[name] = data
            book.add_item(epub.EpubImage(
                uid=f"fig{k}",
                file_name=name,
                media_type=mime,
                content=data,
            ))
        encoders.shutdown()
        if not names:
            return
        named = re.compile(r'(?<=<img src=")images/fig_\d{4}\.encoding(?=")')
        for page in pages:
            for b in page.blocks:
                b.html = named.sub(lambda m: names[m.group(0)], b.html)
        bodies[:] = [page.render() for page in pages]
        page_figures[:] = [[names[n] for n in figs] for figs in page_figures]

    def emit_figure(item: PageItem, caption: PageItem | None, caption_first: bool) -> str:
        """Store the crop in the book and wrap it, with its caption, in one <figure>."""
        nonlocal n_figures, n_blank_figures, n_hand_figures
        if figure_is_a_hand(item.figure):
            n_hand_figures += 1
            item.figure.close()
            return f"<p>{caption.html}</p>" if caption is not None else ""
        if not figure_has_content(item.figure):
            # A blank leaf the layout boxed. Its caption is still kept: a
            # plate's caption sometimes sits on the facing blank.
            n_blank_figures += 1
            item.figure.close()
            return f"<p>{caption.html}</p>" if caption is not None else ""
        art = better_figure(page_paths[nonlocal_page_i[0]], item.box, item.figure)
        enc = _encodable(art)
        if enc is not art and art is not item.figure:
            art.close()
        art = enc

        def encode(art=art, crop=item.figure):
            try:
                return encode_figure(art)
            finally:
                for im in (art, crop):
                    try:
                        im.close()
                    except Exception:
                        pass

        # Encoded on other threads (Pillow releases the GIL). The format is
        # unknown until done, so the page holds a stand-in name that
        # settle_figures replaces. Pending jobs are capped: a plate is tens
        # of megabytes open.
        while sum(1 for _, job in encoding if not job.done()) \
                >= 2 * FIGURE_ENCODERS:
            next(job for _, job in encoding if not job.done()).result()
        name = f"images/fig_{n_figures:04d}.encoding"
        encoding.append((name, encoders.submit(encode)))
        current_figures.append(name)
        n_figures += 1

        # verify recognises a page shown as itself by this alt text.
        alt = f"Page {nonlocal_page_i[0] + 1}, as printed" \
            if item.whole_page else "Figure"
        img_tag = f'<img src="{name}" alt="{alt}" style="max-width:100%"/>'
        if caption is None:
            return f"<figure>{img_tag}</figure>"
        # Keep the caption on the side the printed page had it.
        cap = f"<figcaption>{caption.html}</figcaption>"
        return f"<figure>{cap}{img_tag}</figure>" if caption_first \
            else f"<figure>{img_tag}{cap}</figure>"

    for start in range(0, total, backend.batch_size):
        chunk_paths = page_paths[start : start + backend.batch_size]

        # Read only the pages this cache has not seen; the rest come straight back.
        remembered = [cache.get(p) if cache else None for p in chunk_paths]
        unseen = [p for p, hit in zip(chunk_paths, remembered) if hit is None]
        fresh: dict[str, list[PageItem]] = {}
        if unseen:
            if not warmed:
                # Make the backend prove it can read before its first answer
                # is believed or cached: a cold server returns silent empties.
                why = warm_backend(backend)
                if why is not None:
                    sys.exit(
                        f"the {backend.name} backend is not reading: it "
                        f"{why} on a synthetic page of known words.\n"
                        f"{len(unseen)} page(s) of this book are not in the "
                        f"cache and would be read live — an unserved backend "
                        f"returns empty pages rather than an error, so they "
                        f"would ship blank.\nCheck the inference server "
                        f"(`codicology doctor --full`) and run again; "
                        f"nothing has been written.")
                warmed = True
            opened = [Image.open(p).convert("RGB") for p in unseen]
            fresh = _read_pages_resiliently(unseen, opened, backend, cache)
            for im in opened:
                im.close()

        for path, hit in zip(chunk_paths, remembered):
            nonlocal_page_i[0] = len(bodies)   # the page these figures sit on
            items = hit if hit is not None else fresh[path]
            items = refold_cached_fragments(items)
            items = demote_mislabelled_heads(items, os.path.basename(path))
            items, _nf = route_form_blocks(items)
            n_forms += _nf
            items, _counts = drop_counting_tables(items, path)
            for _n in _counts:
                print(f"    [!] {os.path.basename(path)}: a table of {_n} "
                      f"numbers that only counts, "
                      + ("and neither the page's text layer nor a classical "
                         "reader finds the count on the page"
                         if witness.witness_available() else
                         "which the page's text layer does not hold, and no "
                         "classical reader is installed to ask")
                      + " — left out rather than printed as invention")
            items, _mended = mend_tables(items, path, switches.SECOND_OPINION)
            items, _eqs, _differ = mend_equations(items, path, switches.SECOND_OPINION,
                                                  switches.THIRD_OPINION)
            items, _voted, _ties = vote_scanned_tables(
                items, path, switches.SECOND_OPINION, switches.THIRD_OPINION)
            if switches.SECOND_OPINION is not None and (_voted or _ties):
                _pg = os.path.splitext(os.path.basename(path))[0]
                switches.SECOND_OPINION.figures += len(_voted)
                switches.SECOND_OPINION.changed += [
                    (_pg, "table figure", _a, _b,
                     "the second and third readers read it so")
                    for _a, _b in _voted]
                switches.SECOND_OPINION.ties += [(_pg, *_t) for _t in _ties]
            for _a, _b in _voted:
                print(f"    [+] {os.path.basename(path)}: a scanned table's "
                      f"figure is set by a vote of three readers: {_a} → {_b}")
            if switches.SECOND_OPINION is not None:
                _page = os.path.splitext(os.path.basename(path))[0]
                switches.SECOND_OPINION.tables += len(_mended)
                _own = sum(1 for _e in _eqs if len(_e) > 2
                           and _e[2].startswith("the third reader's own"))
                switches.SECOND_OPINION.equations += len(_eqs) - _own
                switches.SECOND_OPINION.by_third += _own
                switches.SECOND_OPINION.differ += len(_differ)
                switches.SECOND_OPINION.changed += [(_page, "equation", *_e)
                                           for _e in _eqs]
                switches.SECOND_OPINION.changed += [
                    (_page, "table", f"held {_w} of the {_p} figures the PDF "
                     f"prints in its place", f"holds {_n}"
                     + (f"; also prints {', '.join(_o)}, which the PDF does "
                        f"not" if _o else ""))
                    for _p, _w, _n, _o in _mended]
                switches.SECOND_OPINION.listed += [(_page, *_d) for _d in _differ]
            for _was, _now, *_why in _eqs:
                print(f"    [+] {os.path.basename(path)}: an equation "
                      + (f"is set by a vote of three readers ({_why[0]})"
                         if _why else
                         "the second reader reads otherwise is set as it "
                         "reads it")
                      + f": {_was[:60]} → {_now[:60]}")
            for _one, _other, *_why in _differ:
                print(f"    [?] {os.path.basename(path)}: the two readers "
                      f"differ on an equation"
                      + (f" ({_why[0][:120]})" if _why else
                         " and nothing on the page says which is right")
                      + f" — the first is kept; worth a look:\n"
                      f"          first:  {_one[:110]}\n"
                      f"          second: {_other[:110]}")
            for _printed, _was, _now, _odd in _mended:
                print(f"    [+] {os.path.basename(path)}: a table held {_was} "
                      f"of the {_printed} figures the PDF prints in its "
                      f"place; the second reader's holds {_now} and is "
                      f"printed instead"
                      + (f" (it also prints {', '.join(_odd)}, which the PDF "
                         f"does not: worth a look)" if _odd else ""))
            for _printed, _held in tables_short_of_figures(items, path):
                print(f"    [?] {os.path.basename(path)}: a table holds "
                      f"{_held} of the {_printed} figures the PDF prints in "
                      f"its place — left as read; worth a look")
            _unsure = unvouched_reading(items, path, questioned=bool(_counts))
            _ink = _page_core_ink(path) if _unsure is not None else None
            if _unsure is not None and _ink is not None \
                    and _ink < PHANTOM_CORE_INK:
                # Unvouched words on paper with no ink: the leaf behind, read
                # through. There is nothing to picture.
                _n = sum(len(_strip_tags(it.html).split()) for it in items
                         if it.html and not it.is_furniture)
                items = [it for it in items if it.is_furniture]
                n_unvouched += 1
                print(f"    [!] {os.path.basename(path)}: {_n} words the "
                      f"recogniser scored {_unsure[0]:.2f}, no witness reads "
                      f"more than {_unsure[1]:.0%} of them, and the paper "
                      f"holds no ink — left empty rather than printed as "
                      f"invention")
            elif _unsure is not None:
                _shown = _page_picture(path)
                if _shown is not None:
                    _n = sum(len(_strip_tags(it.html).split()) for it in items
                             if it.html and not it.is_furniture)
                    _kept = sum(len(_strip_tags(it.html).split())
                                for it in _unsure[2])
                    items = [it for it in items if it.is_furniture] \
                        + [_shown] + _unsure[2]
                    n_unvouched += 1
                    _why = (f"{_n} words read beside the table it invented, "
                            f"and no witness reads more than "
                            f"{_unsure[1]:.0%} of them" if _counts and _n else
                            "nothing left beside the table it invented"
                            if _counts else
                            f"{_n} words the recogniser scored "
                            f"{_unsure[0]:.2f}, and no witness reads more "
                            f"than {_unsure[1]:.0%} of them on the page")
                    print(f"    [!] {os.path.basename(path)}: {_why} — shown "
                          f"as a picture of the page rather than printed as "
                          f"invention"
                          + (f", with the {_kept} words of {len(_unsure[2])} "
                             f"block(s) a witness does read printed beneath it"
                             if _unsure[2] else ""))
            # Furniture is set aside, never merely deleted: its text is the
            # folio audit's evidence, already recognised at full resolution.
            page = Page(index=len(bodies), path=path,
                        furniture=[Block.of(it) for it in items if it.is_furniture],
                        furniture_known=(hit is None) or (
                            cache is not None and cache.knows_furniture(path)))
            furn_numbers = {m for it in items if it.is_furniture and it.html
                            for m in re.findall(r"\d{1,3}",
                                                _strip_tags(it.html))}
            items = [it for it in items if not it.is_furniture]
            _lone = any(it.html and it.figure is None and re.fullmatch(
                r"\d{1,3}", _strip_tags(it.html).strip()) for it in items)
            _ra, _sp = reattach_orphan_markers(
                items, furn_numbers, marker_seq_state,
                typeset_body_size_text_in(path) if _lone else None)
            n_reattached += _ra
            n_phantoms += _sp
            if strip_furniture:
                items = strip_running_heads(items)
            items, _dbl, _held = drop_doubled_boxes(items, path)
            n_doubled += _dbl
            items = recover_placeholder_figures(items, path)
            items = recover_orphan_artwork(items, path, _held)
            items = recover_vector_artwork(items, path, _held)
            current_figures: list[str] = []

            def figure_block(fig: PageItem, cap: "PageItem | None",
                             caption_first: bool) -> None:
                """The figure and caption as one block; the caption alone if
                the figure is not worth keeping; else nothing."""
                html_ = emit_figure(fig, cap, caption_first=caption_first)
                if html_.startswith("<figure>"):
                    page.blocks.append(Block.of(
                        fig, html=html_, caption=cap.html if cap is not None else None))
                elif html_:
                    page.blocks.append(Block.of(cap, html=html_))

            i = 0
            while i < len(items):
                item = items[i]
                nxt = items[i + 1] if i + 1 < len(items) else None

                # Books caption above as well as below, so bind a caption on
                # either side of the image rather than assuming one convention.
                if item.is_caption and nxt is not None and nxt.figure is not None:
                    figure_block(nxt, item, caption_first=True)
                    i += 2
                    continue

                if item.figure is not None:
                    if nxt is not None and nxt.is_caption:
                        figure_block(item, nxt, caption_first=False)
                        i += 2
                    else:
                        figure_block(item, None, caption_first=False)
                        i += 1
                    continue

                # The layout's Footnote label outranks shape heuristics: draw
                # the <hr/> the foot linker keys on where the recogniser did
                # not. A table's own notes are not the page's feet; the rule
                # goes above the page's own feet instead.
                if (item.label == "Footnote" or _list_feet(items, i)) \
                        and "<hr/>" not in page.render() \
                        and not _table_note(items, i) \
                        and not any(it.label == "Footnote"
                                    and not _table_note(items, j)
                                    for j, it in enumerate(items[:i])):
                    page.blocks.append(Block(kind="rule", html="<hr/>"))
                    n_label_rules += 1
                page.blocks.append(Block.of(item))
                i += 1
            pages.append(page)
            bodies.append(page.render())
            page_figures.append(current_figures)
        done = min(start + len(chunk_paths), total)
        note = f" ({cache.hits} from cache)" if cache and cache.hits else ""
        print(f"    OCR'd {done}/{total} pages…{note}")
        progress.emit(event="progress", phase="ocr", done=done, total=total,
                      note=f"{cache.hits} from cache"
                           if cache and cache.hits else "")

    settle_figures()
    if cache:
        if cache.refiled:
            print(f"  OCR cache: {cache.refiled} reading(s) refiled under "
                  f"their pages' pixels; a later build finds them without "
                  f"the old encoding")
        cache.save()
    return ReadPages(bodies, page_figures, figure_data,
                     n_figures, n_blank_figures,
                     n_label_rules, n_reattached, n_phantoms, n_forms,
                     n_hand_figures, n_doubled,
                     pages)


def turn_sideways_bodies(page_paths: list, cache: "OCRCache | None",
                         backend) -> list:
    """Turn the body of each page noted sideways (see TURN_MIN_CONFIDENCE),
    from its first reading as it lies, and put the turned sheet in its
    place in `page_paths`. Returns the pages turned, by index. With
    --cache-only and no cached reading, the page is left."""
    turned = []
    for k, path in enumerate(page_paths):
        try:
            with open(path + ".source.json", encoding="utf-8") as fh:
                src = json.load(fh)
        except (OSError, ValueError):
            continue
        how = src.get("sideways")
        if not how or src.get("turned"):
            continue
        items = cache.get(path) if cache is not None else None
        if items is None:
            if switches.CACHE_ONLY or backend is None:
                continue
            if warm_backend(backend) is not None:
                continue
            with Image.open(path) as im:
                img = im.convert("RGB")
            items = _read_pages_resiliently([path], [img], backend, cache).get(path)
            img.close()
            if items is None:
                continue
        furniture = [it.box for it in items if it.is_furniture and it.box]
        with Image.open(path) as im:
            sheet = _body_turned(im.convert("RGB"), how["degrees"], furniture)
        target = os.path.splitext(path)[0] + ".png"
        for old in (path + ".key", path + ".key1"):
            if os.path.exists(old):
                os.remove(old)
        if target != path and os.path.exists(path):
            os.remove(path)
        with open(target + ".key", "w", encoding="ascii") as fh:
            fh.write(_pixel_key(sheet))
        sheet.save(target, "PNG", dpi=(300, 300), compress_level=1)
        for side in (".source.json", ".layer.txt"):
            if target != path and os.path.exists(path + side):
                os.replace(path + side, target + side)
        # The turned sheet is a facsimile: nothing may be asked of the PDF
        # by position on it.
        src.update(turned={**how, "furniture": len(furniture)}, facsimile=True)
        with open(target + ".source.json", "w", encoding="utf-8") as fh:
            json.dump(src, fh)
        page_paths[k] = target
        turned.append(k)
    if turned:
        print(f"    turned upright, printed sideways: page(s) "
              + ", ".join(f"{k + 1}" for k in turned)
              + " (the body turned; head and page number kept as printed)")
    return turned


def warm_backend(backend) -> "str | None":
    """Prove the recogniser is serving before any of its answers are kept.

    Surya returns an empty result, not an error, when its server is absent
    or waking, so a synthetic page of known words is read first. Only surya
    is probed: the other backends raise.

    Returns None when the backend answers, or what came back instead.
    """
    if getattr(backend, "name", "") != "surya":
        return None
    from .doctor import _EXPECTED, _MIN_MATCHED, _test_page
    try:
        items = backend.run_items([_test_page()])[0]
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    text = " ".join(_strip_tags(it.html or "") for it in items)
    if len(_EXPECTED & set(re.findall(r"[a-z]+", text.lower()))) >= _MIN_MATCHED:
        return None
    seen = " ".join(text.split())
    return f"read {seen[:60]!r}" if seen else "read nothing at all"


def _read_pages_resiliently(paths: list[str], images: list,
                            backend: "OCRBackend", cache: "OCRCache | None"
                            ) -> "dict[str, list[PageItem]]":
    """
    One OCR round with a guard: an empty read of an inked page is a failed
    call, not a blank page. It gets one solo retry, and nothing empty is
    cached unless the page is genuinely blank.
    """
    def has_text(items):
        """Whether the read produced anything the book is made of. A picture
        counts, or a plate would never be cached."""
        return any((it.figure is not None
                    or (it.html and _strip_tags(it.html).strip()))
                   for it in items if not it.is_furniture)

    def has_words(items):
        return any(it.html and _strip_tags(it.html).strip()
                   for it in items if not it.is_furniture)

    def unread_blocks(k=0):
        counts = getattr(backend, "last_unread_blocks", None) or []
        return counts[k] if k < len(counts) else 0

    out: dict[str, list[PageItem]] = {}
    batch = backend.run_items(images)
    unread = [unread_blocks(k) for k in range(len(images))]
    for k, (path, img, items) in enumerate(zip(paths, images, batch)):
        # The result came from the page's own layer because the reader
        # failed: shipped, never cached.
        provisional = False
        # The outcome to cache when the page's own text stands in, so later
        # builds are served the same way.
        keep: "list | None" = None
        # Words were sent to be read and came back missing.
        silent = False
        if unread[k] and not has_words(items):
            retry = backend.run_items([img])[0]
            if has_words(retry):
                items = retry
            else:
                # Pictures without text: keep the pictures, take the text from
                # the page's own layer, and cache nothing so it is read again.
                silent = provisional = True
                restored = _native_layer_body(path)
                if restored:
                    items = list(items) + restored
                print(f"    [!] {os.path.basename(path)}: "
                      f"{unread[k]} block(s) sent to be read came back "
                      f"with nothing, twice — "
                      + ("its text restored from the page's own "
                         "born-digital layer" if restored else
                         "left without its text")
                      + "; not cached")
        elif not has_text(items) and figure_has_content(img):
            retry = backend.run_items([img])[0]
            if has_text(retry):
                items = retry
            else:
                # Nothing at all from an inked page, not even the layout.
                silent = True
                # A scan stays empty and uncached. A born-digital page gets
                # its own text; a blank leaf's layer restores to nothing.
                restored = _native_layer_body(path)
                if restored:
                    items, provisional = restored, True
                    print(f"    [!] {os.path.basename(path)}: read empty "
                          f"twice — restored from the page's own "
                          f"born-digital text")

        # The opposite failure: text the page does not hold. A second reading
        # decides: a real page reads back the same, an invented one usually
        # does not.
        why = _looks_fabricated(items, img, path) \
            or _contradicts_layer(items, path)
        if why is None and not _layer_can_testify(path):
            # No layer to testify. A classical OCR's silence where the model
            # read paragraphs earns one re-read, not a verdict (it also goes
            # silent on faint pages); stability decides.
            n_ours = len(re.findall(r"[a-z]{3,}", " ".join(
                _strip_tags(it.html) for it in items
                if it.html and not it.is_furniture).lower()))
            if n_ours >= LAYER_MIN_WORDS:
                n_tess = witness._classical_word_count(path)
                if n_tess is None:
                    # The only witness is missing: the page passes unexamined,
                    # but is counted.
                    switches.UNWITNESSED["fabrication"] += 1
                elif n_tess < 5:
                    second = backend.run_items([img])[0]
                    if _reading_agrees(items, second) < 0.5:
                        why = ("read paragraphs where a classical OCR reads "
                               "nothing, and told a different story twice")
                        restored = _native_layer_body(path)
                        items = restored or []
                        provisional = bool(restored)
                        keep = []
                        print(f"    [!] {os.path.basename(path)}: {why} — "
                              + ("restored from the page's own born-digital "
                                 "text" if restored else
                                 "left unread rather than filled with "
                                 "invention"))
                        if not restored:
                            _read_pages_resiliently.refused.append(path)
        elif why is not None:
            second = backend.run_items([img])[0]
            why2 = _looks_fabricated(second, img, path) \
                or _contradicts_layer(second, path)
            if why2 is None:
                # A clean second reading is the answer, however different.
                items, why = second, None
            else:
                why = (why if why == why2 else
                       f"{why}, and again on a second look ({why2})")
                items = _native_layer_body(path) or []
                provisional = bool(items)
                keep = []
            if why is not None:
                restored = bool(items)
                print(f"    [!] {os.path.basename(path)}: {why} — "
                      + ("restored from the page's own born-digital text"
                         if restored else
                         "left unread rather than filled with invention"))
                if not restored:
                    _read_pages_resiliently.refused.append(path)

        out[path] = items
        # A hard page or a stopped recogniser: probe the backend at the first
        # such page of a run and every SILENT_RUN after.
        if silent:
            run = _read_pages_resiliently.silent
            run.append(path)
            if len(run) == 1 or len(run) % SILENT_RUN == 0:
                why = warm_backend(backend)
                if why is not None:
                    if cache is not None:
                        cache.save()
                    first = os.path.basename(run[0])
                    sys.exit(
                        f"the {backend.name} backend has stopped reading: "
                        + (f"{first} came back without its text"
                           if len(run) == 1 else
                           f"{len(run)} pages running came back without "
                           f"their text, from {first} on")
                        + f", and asked for a synthetic page of known words "
                        f"it {why}.\nNo book was written. Every page read "
                        f"before that is in the cache, and none of these "
                        f"is, so running this again once the backend is "
                        f"healthy carries on from {first}.")
        elif has_words(items):
            _read_pages_resiliently.silent.clear()
        if keep is not None and cache is not None:
            # Read twice, wrong twice, with text: a working recogniser gives
            # the same reading every time, so the outcome is kept and later
            # builds need not ask. An empty read is not kept: that is also
            # what an intermittently failing recogniser looks like.
            cache.put(path, keep, outcome="layer")
            print(f"    [~] {os.path.basename(path)}: remembered as a page the "
                  f"reader cannot give, so later builds need not ask again")
        elif provisional:
            # A layer restore is not empty, so it passes the empty-read guard,
            # but it is one paragraph without headings or markers. It ships in
            # this build and is never cached.
            _read_pages_resiliently.restored.append(path)
        elif cache is not None:
            if has_text(items) or not figure_has_content(img):
                cache.put(path, items)
    return out


_read_pages_resiliently.refused = []


_read_pages_resiliently.restored = []


_read_pages_resiliently.silent = []     # the run of pages now without text


SILENT_RUN = 3          # in a run of such pages, how often the proof is asked


def _collect_page_items(page_paths: list[str], backend: "OCRBackend",
                        ocr_cache: str | None,
                        cache_obj: "OCRCache | None" = None
                        ) -> list[list[PageItem]]:
    """Every page's items, through the same cache the EPUB build fills.
    Pass `cache_obj` to share an already-loaded cache: loading is costly."""
    cache = cache_obj if cache_obj is not None else (
        OCRCache(ocr_cache, backend.name, getattr(backend, "langs", ["en"]))
        if ocr_cache else None)
    out: list[list[PageItem]] = []
    for start in range(0, len(page_paths), backend.batch_size):
        chunk = page_paths[start:start + backend.batch_size]
        remembered = [cache.get(p) if cache else None for p in chunk]
        unseen = [p for p, hit in zip(chunk, remembered) if hit is None]
        fresh: dict[str, list[PageItem]] = {}
        if unseen:
            opened = [Image.open(p).convert("RGB") for p in unseen]
            fresh = _read_pages_resiliently(unseen, opened, backend, cache)
            for im in opened:
                im.close()
        out.extend(hit if hit is not None else fresh[p]
                   for p, hit in zip(chunk, remembered))
    if cache is not None:
        cache.save()
    return out


def page_texts(page_paths: list[str], backend: "OCRBackend",
               ocr_cache: str | None = None) -> list[str]:
    """
    The words on each page, through the same cache the EPUB build uses, so
    the book is read only once.
    """
    cache = OCRCache(ocr_cache, backend.name, getattr(backend, "langs", ["en"])) \
        if ocr_cache else None
    out: list[str] = []
    batch = max(1, getattr(backend, "batch_size", 4))
    for start in range(0, len(page_paths), batch):
        chunk = page_paths[start:start + batch]
        pending, cached = [], {}
        for p in chunk:
            hit = cache.get(p) if cache else None
            if hit is None:
                pending.append(p)
            else:
                cached[p] = " ".join(_strip_tags(it.html) for it in hit
                                     if it.html and not it.is_furniture)
        if pending:
            opened = [Image.open(p).convert("RGB") for p in pending]
            got = _read_pages_resiliently(pending, opened, backend, cache)
            for im in opened:
                im.close()
            for p in pending:
                cached[p] = " ".join(_strip_tags(it.html) for it in got[p]
                                     if it.html and not it.is_furniture)
        out.extend(cached.get(p, "") for p in chunk)
        print(f"    read {min(start + batch, len(page_paths))}/{len(page_paths)} pages…")
    if cache:
        cache.save()
    return out
