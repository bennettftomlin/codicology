"""A page's pictures: taken from the PDF at native size where confirmed,
rendered or cropped otherwise; hands, blank leaves, repeated ornaments and
already-read type left out; artwork the layout missed recovered; each encoded
as the smaller of PNG and JPEG.
"""
from __future__ import annotations

import cv2
import glob
import io
import json
import numpy as np
import os
import re
from PIL import Image, ImageFilter
from collections import Counter
from .capture import _skin_mask
from .furniture import FURNITURE_PAGES
from .markup import _strip_tags
from .model import PageItem
from .opinions import _figures, _typeset_text_in
from .pdf_frame import _box_iou, _normalized_to_pdf, _page_frame, _pdf_box_to_normalized, native_orientation


# Surya sometimes returns artwork as a text block holding only a source-less
# <img>. The block's box lets the picture be cut from the page afterwards,
# so existing caches can be repaired without re-reading.
PLACEHOLDER_IMG = re.compile(r"<img(?![^>]*\bsrc=)[^>]*>")


def _picture_signature(data: bytes) -> "tuple | None":
    """A coarse fingerprint of what a picture looks like (a 16x32 thumbnail
    pattern), not its size: many distinct diagrams share one width."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            small = im.convert("L").resize((16, 32))
            px = list(small.getdata())
    except Exception:
        return None
    if not px:
        return None
    avg = sum(px) / len(px)
    bits = tuple(p > avg for p in px)
    # A flat image signs as all-False, the same for every blank or solid
    # picture; decline to sign rather than group them as one.
    if not any(bits):
        return None
    return (len(px), bits)


def find_image_furniture(page_figures: list[list[str]],
                         figure_data: dict) -> set:
    """The pictures that are page furniture rather than figures: anything
    that appears identically on FURNITURE_PAGES or more pages, such as a
    margin ornament. A unique picture can never be caught.
    """
    by_sig: dict = {}
    for page_no, names in enumerate(page_figures):
        for name in names:
            data = figure_data.get(name)
            if data is None:
                continue
            sig = _picture_signature(data)
            if sig is None:
                continue
            entry = by_sig.setdefault(sig, ([], set()))
            entry[0].append(name)
            entry[1].add(page_no)
    doomed = set()
    for names, pages in by_sig.values():
        if len(names) >= FURNITURE_PAGES and len(pages) >= FURNITURE_PAGES:
            doomed.update(names)
    return doomed


# find_ruled_boxes is told only which regions are already figures, so a ruled
# region the layout did make a block of (a table, a boxed note, a placeholder
# picture) is cut out as a picture too. Only a ruled-border picture is ever
# dropped, and only where another block covers the same box.
#
# The dropped box still counts as covered for the passes that look for
# unboxed artwork, so they behave as if the picture stood there.
DOUBLED_BOX_OVERLAP = 0.8


# Where no single block has the box's outline (a box holding two blocks, or a
# cell of a one-block table), the PDF settles it on a typeset page: a box of
# only type and rules whose words the page has read is dropped. A box with a
# picture or drawing, or with unread words, stays. Scans are left alone: they
# have no such record, and their boxes can be content.
BOX_WORDS_READ = 0.9     # of the words the box prints, on the page as read


def _box_holds_only_type(page, box) -> bool:
    """Whether the PDF puts nothing inside this box but type and rules."""
    frame = _page_frame(page)
    inner = (box[0] + 0.008, box[1] + 0.006, box[2] - 0.008, box[3] - 0.006)
    span = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if span <= 0:
        return False

    def inside(nb):
        return max(0.0, min(nb[2], inner[2]) - max(nb[0], inner[0])) \
            * max(0.0, min(nb[3], inner[3]) - max(nb[1], inner[1]))

    whole = (box[2] - box[0]) * (box[3] - box[1])
    for obj in page.get_objects(max_depth=4):
        if obj.type not in (2, 3, 4):       # a path, an image, a shading
            continue
        b = obj.get_bounds()
        nb = _pdf_box_to_normalized(b, frame)
        if nb[2] < inner[0] or nb[0] > inner[2] \
                or nb[3] < inner[1] or nb[1] > inner[3]:
            continue
        if obj.type == 3:
            if inside(nb) > 0.02 * span:
                return False
            continue
        if obj.type == 4:
            return False
        w, h = b[2] - b[0], b[3] - b[1]
        if min(w, h) < 2.5 or max(w, h) < 9:
            continue                        # a rule; a bullet or a tick
        area = (nb[2] - nb[0]) * (nb[3] - nb[1])
        if area > 0 and max(0.0, min(nb[2], box[2]) - max(nb[0], box[0])) \
                * max(0.0, min(nb[3], box[3]) - max(nb[1], box[1])) \
                >= 0.85 * whole:
            continue                        # the box's own border
        if inside(nb) >= 0.6 * area or inside(nb) > 0.05 * span:
            return False
    return True


_BOX_WORD = re.compile(r"[a-z0-9]+")


def _typeset_boxes_already_read(items: list, ruled: list, page_path: str
                                ) -> set:
    """ids of the ruled-border pictures that hold only type the page has."""
    try:
        with open(page_path + ".source.json") as fh:
            src = json.load(fh)
        if src.get("facsimile") or src.get("scan"):
            return set()
        import pypdfium2 as pdfium
        page = pdfium.PdfDocument(src["pdf"])[src["page"]]
        frame = _page_frame(page)
        textpage = page.get_textpage()
    except Exception:
        return set()
    said = Counter(_BOX_WORD.findall(" ".join(
        _strip_tags(it.html) for it in items
        if it.html and it.figure is None).lower()))
    gone = set()
    for fig in ruled:
        try:
            printed = Counter(_BOX_WORD.findall(textpage.get_text_bounded(
                **_normalized_to_pdf(fig.box, frame)).lower()))
            total = sum(printed.values())
            if total < 2:
                continue                    # an empty box says nothing
            read = sum(min(n, said.get(w, 0)) for w, n in printed.items())
            if read >= BOX_WORDS_READ * total \
                    and _box_holds_only_type(page, fig.box):
                gone.add(id(fig))
        except Exception:
            continue
    return gone


# A generative reader can silently mangle a table of figures. On a typeset
# page the PDF's figures can be counted against the table's: below
# TABLE_FIGURES_HELD, with TABLE_MIN_FIGURES printed, the table is named at
# build time. It is not replaced: some flagged "tables" are indexes.
TABLE_MIN_FIGURES = 10


TABLE_FIGURES_HELD = 0.7


def tables_short_of_figures(items: list, page_path: "str | None"
                            ) -> "list[tuple[int, int]]":
    """(figures printed, figures held) for each rebuilt table on a typeset
    page that holds too few of the figures the PDF prints in its box."""
    tables = [it for it in items if it.html and it.box and it.figure is None
              and "<table" in it.html and not it.is_furniture]
    text_in = _typeset_text_in(page_path) if tables else None
    if text_in is None:
        return []
    short = []
    for it in tables:
        printed = _figures(text_in(it.box))
        total = sum(printed.values())
        if total < TABLE_MIN_FIGURES:
            continue
        held = _figures(_strip_tags(it.html))
        got = sum(min(n, held.get(w, 0)) for w, n in printed.items())
        if got < TABLE_FIGURES_HELD * total:
            short.append((total, got))
    return short


def drop_doubled_boxes(items: list, page_path: "str | None" = None
                       ) -> "tuple[list, int, list]":
    """Return items without the pictures that only repeat what the page
    already has, how many were dropped, and the boxes they stood in."""
    ruled = [it for it in items
             if it.figure is not None and it.label is None and it.box]
    if not ruled:
        return items, 0, []
    gone = set()
    for fig in ruled:
        for it in items:
            if it is fig or it.figure is not None or not it.box \
                    or not it.html \
                    or _box_iou(fig.box, it.box) < DOUBLED_BOX_OVERLAP:
                continue
            if _strip_tags(PLACEHOLDER_IMG.sub("", it.html)).strip():
                gone.add(id(fig))   # the block says what the box holds
            elif PLACEHOLDER_IMG.search(it.html):
                gone.add(id(it))    # the same picture, about to be cut again
    if page_path:
        gone |= _typeset_boxes_already_read(
            items, [f for f in ruled if id(f) not in gone], page_path)
    return ([it for it in items if id(it) not in gone], len(gone),
            [it.box for it in items if id(it) in gone])


def _lies_inside(box, other, share: float = 0.9) -> bool:
    """Whether nearly all of `box` falls within `other`."""
    ix = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    iy = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return area > 0 and ix * iy >= share * area


def recover_placeholder_figures(items: list, page_path: str) -> list:
    """Turn source-less image placeholders back into the pictures they mark."""
    if not any(it.figure is None and it.html and it.box
               and PLACEHOLDER_IMG.search(it.html) for it in items):
        return items
    try:
        page = Image.open(page_path)
        page.load()
    except Exception:
        return items
    out = []
    for it in items:
        if not (it.figure is None and it.html and it.box
                and PLACEHOLDER_IMG.search(it.html)):
            out.append(it)
            continue
        rest = _strip_tags(PLACEHOLDER_IMG.sub("", it.html)).strip()
        if not rest:
            x0, y0 = int(it.box[0] * page.width), int(it.box[1] * page.height)
            x1, y1 = int(it.box[2] * page.width), int(it.box[3] * page.height)
            if x1 - x0 >= 16 and y1 - y0 >= 16:
                out.append(PageItem(figure=page.crop((x0, y0, x1, y1)).copy(),
                                    box=it.box, conf=it.conf))
                continue
        # a placeholder among real words: drop the empty tag (a broken image
        # in every reader) and keep the text
        out.append(it._replace(html=PLACEHOLDER_IMG.sub("", it.html)))
    page.close()
    return out


ORPHAN_TEXT_SHARE = 0.4     # of a stored picture's place that read as text (white between lines counts against it)
# |correlation| under which the stored picture is not what is drawn, at any
# quarter turn (a turned copy measured 0.67, unrelated tiles at most 0.47).
ORPHAN_UNRELATED = 0.5
# A drawing stored as a negative correlates clearly negative with the page.
ORPHAN_NEGATIVE = -0.3


def _touches(a, b, reach: float = 0.01) -> bool:
    """Whether two boxes meet or overlap, within `reach` of the page."""
    return (a[0] <= b[2] + reach and b[0] <= a[2] + reach
            and a[1] <= b[3] + reach and b[1] <= a[3] + reach)


def _unrelated(art: "Image.Image", ref: "Image.Image") -> bool:
    """Whether a stored picture is not what the page draws in its place: no
    match at any quarter turn, and not a negative of it."""
    if _correlation(art, ref) <= ORPHAN_NEGATIVE:
        return False
    return max(abs(_correlation(art.rotate(turn, expand=True), ref))
               for turn in (0, 90, 180, 270)) < ORPHAN_UNRELATED


def _correlation(a: "Image.Image", b: "Image.Image") -> float:
    import numpy as np
    try:
        x = np.asarray(a.convert("L").resize((96, 96)), dtype=np.float32).ravel()
        y = np.asarray(b.convert("L").resize((96, 96)), dtype=np.float32).ravel()
    except Exception:
        return 1.0
    if x.std() < 1e-3 and y.std() < 1e-3:
        return 1.0 if abs(x.mean() - y.mean()) < 8 else 0.0
    if x.std() < 1e-3 or y.std() < 1e-3:
        return 0.0              # a blank tile against a drawing, or the reverse
    return float(np.corrcoef(x, y)[0, 1])


def _read_as_text(items: list, box) -> float:
    """How much of BOX the page's text blocks cover, as a share of it."""
    x0, y0, x1, y1 = box
    area = max(1e-9, (x1 - x0) * (y1 - y0))
    got = 0.0
    for it in items:
        if it.figure is not None or not it.box or it.is_furniture \
                or not (it.html and _strip_tags(it.html).strip()):
            continue
        a0, b0, a1, b1 = it.box
        w, h = min(x1, a1) - max(x0, a0), min(y1, b1) - max(y0, b0)
        if w > 0 and h > 0:
            got += w * h
    return min(1.0, got / area)


def recover_orphan_artwork(items: list, page_path: str,
                           held: "list | tuple" = ()) -> list:
    """Artwork the layout never boxed: images the PDF places where no emitted
    figure is, taken directly. `held` is the boxes of pictures left out
    because a block holds what they showed (drop_doubled_boxes): covered,
    though no figure stands there.
    """
    try:
        with open(page_path + ".source.json") as fh:
            src = json.load(fh)
        if src.get("facsimile"):
            return items            # the page IS the picture; nothing orphaned
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(src["pdf"])
        page = doc[src["page"]]
        frame = _page_frame(page)
    except Exception:
        return items

    covered = [it.box for it in items if it.figure is not None and it.box]
    covered += list(held)
    orphans = []
    try:
        placements = []
        for obj in page.get_objects():
            if not isinstance(obj, pdfium.PdfImage):
                continue
            b = obj.get_bounds()
            placed = _pdf_box_to_normalized(b, frame)
            area = (placed[2] - placed[0]) * (placed[3] - placed[1])
            placements.append((area, placed, obj))
        # On a scan the largest picture is the page itself. A plate stored
        # as its own layer lies on that page; a strip in the PDF's margin
        # (scanner bed, library stamp) was never part of the book.
        own = max(placements, key=lambda t: t[0]) \
            if src.get("scan") and placements else None
        for area, placed, obj in placements:
            if not 0.02 <= area <= 0.9:
                continue            # a logo, or the whole page
            if own is not None:
                if obj is own[2]:
                    continue        # the page itself
                cx, cy = (placed[0] + placed[2]) / 2, (placed[1] + placed[3]) / 2
                if not (own[1][0] <= cx <= own[1][2]
                        and own[1][1] <= cy <= own[1][3]):
                    continue        # off the page the scan shows
            if any(_box_iou(placed, c) >= 0.3 or _lies_inside(placed, c)
                   for c in covered):
                # Already emitted, or part of one: a drawing inside a chart
                # overlaps the chart's whole box too little to count.
                continue
            orphans.append((placed, obj))
    except Exception:
        return items
    if not orphans:
        return items

    decided = []                # (placed, art, hidden)
    for placed, obj in orphans:
        art = None
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                stem = os.path.join(td, "orphan")
                obj.extract(stem)
                found = next(iter(sorted(glob.glob(stem + ".*"))), None)
                if found:
                    with Image.open(found) as native:
                        native.load()
                        art = native.convert("RGB")
        except Exception:
            art = None
        ref = _render_region(page, placed, art.width if art else 800)
        # Stored but not shown: what the page draws there is prose already
        # read. Unrelated, not merely unlike: a negative or turned copy is
        # the same drawing (see _unrelated); a banded drawing keeps every
        # band if one is kept (below).
        hidden = (art is not None and ref is not None and _unrelated(art, ref)
                  and (_read_as_text(items, placed) >= ORPHAN_TEXT_SHARE
                       or not figure_has_content(ref)))
        if art is None or ref is None or not _looks_like_same_picture(art, ref):
            art = ref               # the page as drawn, if the stored pixels
        decided.append((placed, art, hidden))   # cannot be confirmed
    kept = [p for p, a, h in decided if not h and a is not None]
    out = list(items)
    for placed, art, hidden in decided:
        if hidden and not any(_touches(placed, k) for k in kept):
            continue
        if art is None:
            continue
        # slot it in by where it sits, so it reads in the right place
        at = len(out)
        for k, it in enumerate(out):
            if it.box and it.box[1] > placed[1]:
                at = k
                break
        out.insert(at, PageItem(figure=art, box=placed))
    return out


# A table's rules are paths, and a banner or tint touching them would group
# with the rules into a "drawing" of banner, prose and table. So a path inside
# a printed table's box (within this reach: the rule sits a little outside
# the recogniser's box) is the table's and is not looked at.
TABLE_RULE_REACH = 0.02


def recover_vector_artwork(items: list, page_path: str,
                           held: "list | tuple" = ()) -> list:
    """Drawings made of paths rather than pixels: dense path clusters that no
    emitted figure covers, rendered straight from the page. `held` is as in
    recover_orphan_artwork; table rules are excluded (TABLE_RULE_REACH).
    """
    try:
        with open(page_path + ".source.json") as fh:
            src = json.load(fh)
        if src.get("facsimile"):
            return items
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(src["pdf"])
        page = doc[src["page"]]
        frame = _page_frame(page)
        pw, ph = frame[2], frame[3]
    except Exception:
        return items

    tabled = [it.box for it in items
              if it.html and "<table" in it.html and it.box]
    boxes = []
    try:
        for obj in page.get_objects():
            if obj.type != 2:                  # paths only
                continue
            b = obj.get_bounds()
            w, h = b[2] - b[0], b[3] - b[1]
            if w > 0.8 * pw and h < 3:
                continue                        # the running head's rule
            at = _pdf_box_to_normalized(b, frame)
            if any(at[0] >= t[0] - TABLE_RULE_REACH
                   and at[1] >= t[1] - TABLE_RULE_REACH
                   and at[2] <= t[2] + TABLE_RULE_REACH
                   and at[3] <= t[3] + TABLE_RULE_REACH for t in tabled):
                continue                        # a rule of a table we print
            boxes.append(b)
    except Exception:
        return items
    if len(boxes) < 15:
        return items

    # union-find nearby boxes into clusters
    parent = list(range(len(boxes)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    PAD = 8
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b2 = boxes[i], boxes[j]
            if (a[0] - PAD <= b2[2] and b2[0] - PAD <= a[2]
                    and a[1] - PAD <= b2[3] and b2[1] - PAD <= a[3]):
                parent[find(i)] = find(j)
    groups: dict = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(boxes[i])

    covered = [it.box for it in items if it.figure is not None and it.box]
    covered += list(held)
    out = list(items)
    for members in groups.values():
        if len(members) < 15:
            continue
        x0 = min(b[0] for b in members); y0 = min(b[1] for b in members)
        x1 = max(b[2] for b in members); y1 = max(b[3] for b in members)
        placed = _pdf_box_to_normalized((x0, y0, x1, y1), frame)
        area = (placed[2] - placed[0]) * (placed[3] - placed[1])
        if not 0.02 <= area <= 0.9 or (placed[3] - placed[1]) < 0.03:
            continue
        if any(_box_iou(placed, c) >= 0.3 for c in covered):
            continue                            # already a figure
        if any(_box_iou(placed, t) >= 0.3 for t in tabled):
            continue                            # a drawn table, kept as one
        # A cluster holding real prose is a frame around text, not a diagram;
        # labels are short, a paragraph is not.
        inside_items = [it for it in out
                        if it.figure is None and it.box
                        and it.box[0] >= placed[0] - 0.01
                        and it.box[1] >= placed[1] - 0.01
                        and it.box[2] <= placed[2] + 0.01
                        and it.box[3] <= placed[3] + 0.01]
        prose_inside = sum(len(_strip_tags(it.html).split())
                           for it in inside_items if it.html)
        if prose_inside > 40:
            continue
        art = _render_region(page, placed, 1400)
        if art is None:
            continue
        # short labels inside the drawing belong to the drawing
        swallow = {id(it) for it in inside_items
                   if len(_strip_tags(it.html or "").split()) < 15}
        out = [it for it in out if id(it) not in swallow]
        at = len(out)
        for k, it in enumerate(out):
            if it.box and it.box[1] > placed[1]:
                at = k
                break
        out.insert(at, PageItem(figure=art, box=placed))
    return out


def _looks_like_same_picture(a: "Image.Image", b: "Image.Image") -> bool:
    """Whether two renderings show the same artwork: the guard that makes
    taking a figure from the PDF safe against a lost transparency mask, a
    rotated placement, or a figure assembled from several bitmaps.
    """
    import numpy as np
    try:
        size = (96, 96)
        x = np.asarray(a.convert("L").resize(size), dtype=np.float32).ravel()
        y = np.asarray(b.convert("L").resize(size), dtype=np.float32).ravel()
    except Exception:
        return False
    flat_x, flat_y = x.std() < 1e-3, y.std() < 1e-3
    if flat_x != flat_y:
        # one is a blank field and the other is a picture — the shape a lost
        # transparency mask takes when it comes back as solid black
        return False
    if flat_x and flat_y:
        return abs(x.mean() - y.mean()) < 8
    corr = float(np.corrcoef(x, y)[0, 1])
    return corr >= 0.85


def _render_region(page, box, want_w: int) -> "Image.Image | None":
    """The page as drawn, cropped to a fractional box, about want_w wide."""
    try:
        pw, _ = page.get_size()
        scale = max(0.5, min(8.0, want_w / max(1e-6, (box[2] - box[0]) * pw)))
        full = page.render(scale=scale,
                           draw_annots=False).to_pil().convert("RGB")
        x0, y0 = int(box[0] * full.width), int(box[1] * full.height)
        x1, y1 = int(box[2] * full.width), int(box[3] * full.height)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        return full.crop((x0, y0, x1, y1)).copy()
    except Exception:
        return None


def _encodable(img: "Image.Image") -> "Image.Image":
    """The picture in a mode both JPEG and PNG accept, or it unchanged.

    PNG refuses CMYK and JPEG refuses alpha. Alpha is composited onto white,
    not dropped, which would uncover whatever lay under the mask.
    """
    if img.mode in ("L", "RGB"):
        return img
    if img.mode == "P" or "A" in img.mode:
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, "white")
        flat.paste(rgba, mask=rgba.split()[-1])
        return flat
    return img.convert("RGB")


def better_figure(page_path: str, box, crop: "Image.Image") -> "Image.Image":
    """The best available rendering of a figure: the PDF's own image where one
    sits exactly there, a fresh lossless render of that region otherwise, and
    the raster crop when neither can be confirmed.
    """
    if box is None or crop is None:
        return crop
    try:
        with open(page_path + ".source.json") as fh:
            src = json.load(fh)
        if src.get("turned"):
            return crop     # the page was turned: the PDF draws it otherwise
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(src["pdf"])
        page = doc[src["page"]]
        frame = _page_frame(page)
    except Exception:
        return crop

    best = None
    try:
        for obj in page.get_objects():
            if not isinstance(obj, pdfium.PdfImage):
                continue
            b = obj.get_bounds()
            placed = _pdf_box_to_normalized(b, frame)
            score = _box_iou(box, placed)
            if score >= 0.6 and (best is None or score > best[0]):
                best = (score, obj, placed)
    except Exception:
        best = None

    if best is not None:
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                stem = os.path.join(td, "fig")
                turns = native_orientation(best[1])
                found = None
                if turns is not None:
                    best[1].extract(stem)
                    found = next(iter(sorted(glob.glob(stem + ".*"))), None)
                if found:
                    with Image.open(found) as native:
                        native.load()
                        native = native.convert("RGB")
                    for op in turns:
                        native = native.transpose(op)
                    # Confirm against the page as drawn in the image's own
                    # footprint, not the block's crop, which is often tighter.
                    ref = _render_region(page, best[2], native.width)
                    if ref is not None and _looks_like_same_picture(native, ref):
                        crop.close()
                        return native
        except Exception:
            pass

    # Otherwise render the region from the page at the crop's resolution,
    # bypassing the page raster's JPEG.
    if src.get("facsimile"):
        # The page is a photograph: rendering only resamples the crop's pixels.
        return crop
    fresh = _render_region(page, box, max(1, crop.width))
    if fresh is not None and _looks_like_same_picture(fresh, crop):
        crop.close()
        return fresh
    return crop


# A figure is encoded both ways and the smaller kept: line art is smaller as
# PNG, photographs as JPEG. The optimised PNG is slow, so it is only tried
# when a fast PNG is within this multiple of the JPEG; beyond it the
# optimised one has never won (winners measured at most 1.69).
FIGURE_PNG_OUT_OF_REACH = 2.5


FIGURE_ENCODERS = max(1, min(8, os.cpu_count() or 1))   # threads, at once


def encode_figure(art: Image.Image) -> "tuple[bytes, str, str]":
    """(bytes, extension, media type) of a figure as the book will carry it."""
    jb = io.BytesIO()
    art.save(jb, "JPEG", quality=88)
    quick = io.BytesIO()
    art.save(quick, "PNG", compress_level=1)
    if quick.tell() <= FIGURE_PNG_OUT_OF_REACH * jb.tell():
        pb = io.BytesIO()
        art.save(pb, "PNG", optimize=True)
        if pb.tell() <= jb.tell():
            return pb.getvalue(), "png", "image/png"
    return jb.getvalue(), "jpg", "image/jpeg"


def _same_file(a: str, b: str) -> bool:
    """Whether two paths name one file, by any spelling or link."""
    try:
        return os.path.samefile(a, b)
    except OSError:             # one of them does not exist yet
        return os.path.abspath(a) == os.path.abspath(b)


# A figure with less ink than this is blank paper (blank crops measured up to
# 0.0007, real pictures from 0.15).
FIGURE_MIN_DETAIL = 0.01


# A figure crop mostly of skin may be the reader's hand (the layout boxes a
# thumb on a blank verso as a Picture).
FIGURE_MAX_SKIN = 0.5


# A hand carries no printed line-work: skin alone also catches aged paper and
# photographs of people. Black-hat ink (map lines, halftone dots, photo
# detail) under this share means smooth flesh (a hand measured 0.00001, the
# faintest real figure 0.0022).
FIGURE_HAND_INK = 0.001


def figure_is_a_hand(img: Image.Image) -> bool:
    """Whether the crop is the reader's hand: mostly skin and with no fine
    dark structure. Either test alone catches portraits or blank leaves.
    """
    try:
        rgb = np.asarray(img.convert("RGB"))
    except (OSError, ValueError):
        return False
    if rgb.shape[0] < 8 or rgb.shape[1] < 8:
        return False
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    if float((_skin_mask(bgr) > 0).mean()) <= FIGURE_MAX_SKIN:
        return False
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    ink = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, kernel)
    return float((ink > 30).mean()) < FIGURE_HAND_INK


def figure_has_content(img: Image.Image) -> bool:
    """Whether a detected figure holds a picture or just blank paper. Ink is
    measured against the image's own local background, since tan paper
    reads as ink against a fixed threshold.
    """
    try:
        g = img.convert("L")
    except (OSError, ValueError):
        return True                     # unreadable: keep it, and let a human judge
    if g.width < 8 or g.height < 8:
        return False
    a = np.asarray(g, dtype=np.float32)
    bg = np.asarray(g.filter(ImageFilter.GaussianBlur(9)), dtype=np.float32)
    return float(((bg - a) > 12).mean()) >= FIGURE_MIN_DETAIL
