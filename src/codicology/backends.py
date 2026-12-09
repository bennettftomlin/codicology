"""The OCR backend: Surya, run through the local inference server, and what
turns its answer into a page's blocks: the layout's labels, ruled boxes
taken for drawings, each block's markup tidied into XHTML, a paragraph
reflowed where the page broke it.
"""
from __future__ import annotations

import cv2
import html
import numpy as np
import os
import statistics
import sys
from PIL import Image
from . import switches
from .markup import _strip_tags
from .model import PageItem


# ══ OCR backends ══════════════════════════════════════════════════════════════

class OCRBackend:
    """Takes a batch of PIL page images, returns one result per page."""

    name = "base"
    batch_size = 1

    def __init__(self, langs: list[str]) -> None:
        self.langs = langs

    def run(self, images: list[Image.Image]) -> list[str]:
        """Plain text, one string per page."""
        raise NotImplementedError

    def run_html(self, images: list[Image.Image]) -> list[str]:
        """XHTML body fragment per page. Backends that recover layout override this."""
        return [
            "".join(f"<p>{html.escape(p)}</p>" for p in reflow_paragraphs(text))
            for text in self.run(images)
        ]

    def run_items(self, images: list[Image.Image]) -> list[list[PageItem]]:
        """Page contents in reading order. Backends that locate figures
        override this; the rest give one markup item per page."""
        return [[PageItem(html=body)] for body in self.run_html(images)]


# Blocks whose pixels are their content: Surya's SKIP_CANON_LABELS less
# BlankPage. They come back with no HTML, so a label missing here silently
# loses the block. tests/test_surya_labels.py checks this against Surya.
FIGURE_LABELS = frozenset({"Picture", "Figure", "Diagram"})


# A ruled box smaller than this fraction of the page is an initial or an
# ornament; larger than the ceiling it is the page's own border.
BOX_MIN_AREA, BOX_MAX_AREA = 0.015, 0.35


# Most ink a ruled box's interior may hold and still read as a drawing; a
# boxed paragraph or table carries far more.
BOX_MAX_INK = 0.20


def find_ruled_boxes(image: Image.Image,
                     claimed: "list[tuple[float, float, float, float]] | None" = None
                     ) -> list[tuple[int, int, int, int]]:
    """
    Ruled boxes (closed rectangles, mostly white inside) the layout model
    swallowed into a text block, such as drawings with text wrapped round.

    `claimed` lists regions (x0, y0, x1, y1) in pixels already emitted as
    figures, so a framed photograph is not added twice.
    """
    g = np.asarray(image.convert("L"), dtype=np.uint8)
    h, w = g.shape[:2]
    ink = (g < 200).astype(np.uint8)
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    page_area = float(w * h)
    boxes: list[tuple[int, int, int, int]] = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh / page_area
        if not BOX_MIN_AREA <= area <= BOX_MAX_AREA:
            continue
        if not 0.25 <= bw / max(1, bh) <= 6.0:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4:
            continue
        # the border must actually be drawn on all four sides
        t = 3
        sides = [ink[y:y + t, x:x + bw], ink[y + bh - t:y + bh, x:x + bw],
                 ink[y:y + bh, x:x + t], ink[y:y + bh, x + bw - t:x + bw]]
        # 0.3, not higher: anti-aliasing puts some of the rule outside the
        # strip. The corner and hollowness tests do the discriminating.
        if min(float(sd.mean()) for sd in sides if sd.size) < 0.3:
            continue
        interior = ink[y + t * 2:y + bh - t * 2, x + t * 2:x + bw - t * 2]
        if interior.size == 0 or float(interior.mean()) > BOX_MAX_INK:
            continue
        if any(not (x1 <= x or x0 >= x + bw or y1 <= y or y0 >= y + bh)
               for x0, y0, x1, y1 in (claimed or [])):
            continue
        boxes.append((x, y, x + bw, y + bh))
    # nested rectangles (a rule drawn double) collapse to the outermost
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for b in boxes:
        if not any(b[0] >= k[0] - 6 and b[1] >= k[1] - 6
                   and b[2] <= k[2] + 6 and b[3] <= k[3] + 6 for k in kept):
            kept.append(b)
    return sorted(kept, key=lambda b: b[1])


CAPTION_LABELS = frozenset({"Caption"})


FURNITURE_LABELS = frozenset({"PageHeader", "PageFooter"})


def _crop_block(image: Image.Image, block, page) -> Image.Image | None:
    """Cut a detected block's polygon out of the page scan. No padding:
    blocks sit a few pixels apart, so a margin pulls in the neighbours."""
    poly = getattr(block, "polygon", None)
    if not poly:
        return None
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]

    # Block coordinates are in the model's frame; rescale via the page box.
    box = getattr(page, "image_bbox", None) or [0, 0, image.width, image.height]
    sx = image.width / max(1e-6, float(box[2]) - float(box[0]))
    sy = image.height / max(1e-6, float(box[3]) - float(box[1]))

    x0 = int(max(0, min(xs) * sx))
    y0 = int(max(0, min(ys) * sy))
    x1 = int(min(image.width, max(xs) * sx))
    y1 = int(min(image.height, max(ys) * sy))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    # crop() is lazy; copy so the result survives closing the source image.
    return image.crop((x0, y0, x1, y1)).copy()


# Elements that end a block. Anything between two of them is inline content.
_BLOCK_TAGS = frozenset({"p", "div", "ul", "ol", "li", "table", "thead", "tbody",
                         "tr", "td", "th", "figure", "figcaption", "blockquote",
                         "pre", "hr", "h1", "h2", "h3", "h4", "h5", "h6"})


# and the ones worth folding INTO. A rule or a table has no running text.
_FOLD_INTO = frozenset({"p", "li", "blockquote", "figcaption",
                        "h1", "h2", "h3", "h4", "h5", "h6"})


# Punctuation that binds to what follows: no space after it when folding.
_NO_SEAM_AFTER = "([{“‘'\"/-–—"


def _needs_seam_space(text: str) -> bool:
    return bool(text) and not text[-1].isspace() and text[-1] not in _NO_SEAM_AFTER


def _fold_loose_inline(div) -> None:
    """Put inline content the model left outside its block back into the
    block before it, as in <p>53.</p><i>Ibid.</i>, p. 51. A block element
    ends the run, so nothing crosses a boundary the model drew.
    """
    # A snapshot: folding moves elements out of div, and iterating the live
    # tree would skip the element after every fold.
    for el in list(div):
        if el.tag not in _FOLD_INTO or el.getparent() is not div:
            continue
        while True:
            nxt = el.getnext()
            tail = el.tail or ""
            if not tail.strip() and (nxt is None or nxt.tag in _BLOCK_TAGS):
                break
            # A closed block leaves a word boundary: without it "53.Ibid."
            # runs together and the note-entry patterns miss it.
            if len(el):
                seam = (el[-1].tail or "")
                if seam and _needs_seam_space(seam):
                    el[-1].tail = seam + " "
                elif not seam and not (el[-1].text or "").endswith(" "):
                    el[-1].tail = " "
            elif _needs_seam_space(el.text or ""):
                el.text += " "
            if tail:
                if len(el):
                    el[-1].tail = (el[-1].tail or "") + tail
                else:
                    el.text = (el.text or "") + tail
                el.tail = None
            if nxt is not None and nxt.tag not in _BLOCK_TAGS:
                el.append(nxt)          # its own tail travels with it


# What may stand in a page's body without a paragraph round it.
_STANDS_ALONE = _BLOCK_TAGS | {"math", "img", "svg", "section", "aside",
                               "dl", "caption"}


def _wrap_loose_inline(div) -> None:
    """Wrap running text left outside every block in a paragraph, so loose
    fragments (often a bare <b>heading</b>) do not run into each other.
    Runs after _fold_loose_inline."""
    from lxml import etree

    nodes = []
    if div.text:
        nodes.append(div.text)
        div.text = None
    for child in list(div):
        tail, child.tail = child.tail, None
        div.remove(child)
        nodes.append(child)
        if tail:
            nodes.append(tail)
    para = None
    for node in nodes:
        if isinstance(node, str):
            if para is None:
                if not node.strip():
                    continue            # white space between two blocks
                para = etree.SubElement(div, "p")
                para.text = node.lstrip()
            elif len(para):
                para[-1].tail = (para[-1].tail or "") + node
            else:
                para.text = (para.text or "") + node
        elif node.tag in _STANDS_ALONE and not (
                node.tag == "math" and node.get("display") != "block"):
            para = None
            div.append(node)
        else:
            if para is None:
                para = etree.SubElement(div, "p")
            para.append(node)
    for para in list(div):
        # a wordless paragraph is unwrapped; a placeholder picture is looked
        # for bare
        if para.tag == "p" and para.get("id") is None \
                and not "".join(para.itertext()).strip():
            at = div.index(para)
            for inner in reversed(list(para)):
                if inner.tag != "br":
                    div.insert(at, inner)
            if not len(para) or all(k.tag == "br" for k in para):
                div.remove(para)


def _to_xhtml(fragment: str) -> str:
    """Reparse model-generated HTML into well-formed XHTML for the EPUB."""
    try:
        from lxml import etree
        from lxml import html as lhtml

        div = lhtml.fragment_fromstring(fragment, create_parent="div")
    except Exception:
        return f"<p>{html.escape(_strip_tags(fragment))}</p>"

    _fold_loose_inline(div)
    _wrap_loose_inline(div)
    return "".join(etree.tostring(child, method="xml", encoding="unicode")
                   for child in div)


# Surya's llama.cpp server sizes its KV cache as slots x 12k tokens; its
# default of 8 slots doubles the 4-page batches sent here and is pure memory.
# Four measured as fast as eight, fewer slower. Must be set before surya
# reads its settings.
os.environ.setdefault("SURYA_INFERENCE_PARALLEL", "4")


def llamacpp_safe_schemas() -> int:
    r"""Rewrite `\d` to `[0-9]` in surya's guided-decoding schemas, in place.

    llama.cpp's grammar parser has no `\d`, so every guided layout request
    failed, and surya's block-by-block fallback for a failed page read
    nothing.

    The dicts are shared by reference across surya modules, so the edit
    reaches every caller; it must run before a predictor is built.
    Idempotent. Returns the number of patterns rewritten.
    """
    try:
        from surya.inference import prompts
    except ImportError:
        return 0        # an older surya: no guided schemas to repair
    n = 0
    for name in ("LAYOUT_JSON_SCHEMA", "TABLE_REC_JSON_SCHEMA"):
        schema = getattr(prompts, name, None) or {}
        for prop in schema.get("items", {}).get("properties", {}).values():
            pat = prop.get("pattern")
            if pat and "\\d" in pat:
                prop["pattern"] = pat.replace("\\d", "[0-9]")
                n += 1
    return n


def set_pages_in_flight(n: int) -> None:
    """Set how many pages are read at once: the batch size and the server's
    slots together, which must match. Must run before surya is imported."""
    os.environ["SURYA_INFERENCE_PARALLEL"] = str(n)
    SuryaBackend.batch_size = n


class SuryaBackend(OCRBackend):
    """
    Surya through RecognitionPredictor, called as rec(images): the page comes
    back as layout blocks carrying HTML, ordered by `reading_order`. Only the
    API of the pinned release (pyproject.toml) is supported.

    Needs a `llama-server` binary on PATH (`brew install llama.cpp`), or
    LLAMA_CPP_BINARY set.
    """

    name = "surya"
    batch_size = 4
    # Recognition ignores the language list, so OCRCache leaves it out of
    # the cache tag.
    language_blind = True

    _NOT_THERE = (
        "Could not find Surya's RecognitionPredictor. Install the "
        "release this package pins: pip install 'codicology[surya]'.\n"
        "If Surya is installed and this still fails, its API has "
        "moved — check the installed version with\n"
        "  python -c \"import importlib.metadata as m; "
        "print(m.version('surya-ocr'))\"\n"
        "then adjust SuryaBackend.\n")

    def __init__(self, langs: list[str]) -> None:
        super().__init__(langs)
        self._shape: str | None = None
        self._rec = None
        # Check Surya is installed now; the predictor, which starts the
        # server, waits for the first page that must be read.
        import importlib.util
        if "surya.recognition" not in sys.modules:
            try:
                found = importlib.util.find_spec("surya.recognition")
            except (ImportError, ValueError) as exc:
                raise RuntimeError(self._NOT_THERE
                                   + f"Underlying import error: {exc}") from exc
            if found is None:
                raise RuntimeError(self._NOT_THERE
                                   + "Underlying import error: no module "
                                     "named surya.recognition")

    def _load(self) -> None:
        if switches.CACHE_ONLY:
            # Not an exception a retry could catch.
            sys.exit("--cache-only: a page was sent to be read. Nothing "
                     "more was done. Build without the flag to read it.")
        llamacpp_safe_schemas()     # before any predictor: the fallback's layout
        try:
            from surya.recognition import RecognitionPredictor
        except ImportError as exc:
            raise RuntimeError(self._NOT_THERE
                               + f"Underlying import error: {exc}") from exc
        self._rec = RecognitionPredictor()
        self._shape = "predictor"

    def _predict(self, images: list[Image.Image]):
        if self._rec is None:
            self._load()
        switches.READ_THIS_RUN["pages"] += len(images)
        return self._rec(images)

    def _page_fragments(self, images: list[Image.Image]) -> list[list[str]]:
        """Per page, the usable HTML fragments in reading order."""
        pages: list[list[str]] = []
        for pred in self._predict(images):
            blocks = getattr(pred, "blocks", None) or []
            ordered = sorted(blocks, key=lambda b: getattr(b, "reading_order", 0))
            pages.append([
                b.html for b in ordered
                if getattr(b, "html", "") and not getattr(b, "skipped", False)
                and not getattr(b, "error", False)
            ])
        return pages

    def run(self, images: list[Image.Image]) -> list[str]:
        return [
            "\n\n".join(filter(None, (_strip_tags(f) for f in frags)))
            for frags in self._page_fragments(images)
        ]

    def run_html(self, images: list[Image.Image]) -> list[str]:
        return ["".join(_to_xhtml(f) for f in frags) for frags in self._page_fragments(images)]

    def run_items(self, images: list[Image.Image]) -> list[list[PageItem]]:
        pages: list[list[PageItem]] = []
        # Per page: text blocks that came back empty or in error. The only
        # trace a dead recognition server leaves, since layout still returns.
        self.last_unread_blocks: list[int] = []
        for image, pred in zip(images, self._predict(images)):
            blocks = getattr(pred, "blocks", None) or []
            unread = sum(1 for b in blocks
                         if not getattr(b, "skipped", False)
                         and (getattr(b, "error", False)
                              or not getattr(b, "html", "")))
            self.last_unread_blocks.append(unread)

            items: list[PageItem] = []
            tops: list[float] = []          # each item's top edge, for box placement
            claimed: list[tuple[float, float, float, float]] = []
            box = getattr(pred, "image_bbox", None) or [0, 0, image.width, image.height]
            sx = image.width / max(1e-6, float(box[2]) - float(box[0]))
            sy = image.height / max(1e-6, float(box[3]) - float(box[1]))

            def block_top(b) -> float:
                poly = getattr(b, "polygon", None)
                return min(float(q[1]) for q in poly) * sy if poly else 0.0

            def block_box(b) -> tuple | None:
                poly = getattr(b, "polygon", None)
                if not poly:
                    return None
                xs = [float(q[0]) * sx for q in poly]
                ys = [float(q[1]) * sy for q in poly]
                return (min(xs) / image.width, min(ys) / image.height,
                        max(xs) / image.width, max(ys) / image.height)

            for b in sorted(blocks, key=lambda b: getattr(b, "reading_order", 0)):
                label = getattr(b, "label", "")
                if label in FURNITURE_LABELS:
                    # Kept, flagged, for the folio audit; never in the body.
                    frag = getattr(b, "html", "")
                    if frag and not getattr(b, "skipped", False) \
                            and not getattr(b, "error", False):
                        items.append(PageItem(html=_to_xhtml(frag),
                                              is_furniture=True,
                                              box=block_box(b),
                                              conf=getattr(b, "confidence", None),
                                              label=label or None))
                        tops.append(block_top(b))
                    continue
                if label in FIGURE_LABELS:
                    # Figures come back skipped with no HTML: crop the pixels.
                    crop = _crop_block(image, b, pred)
                    if crop is not None:
                        items.append(PageItem(figure=crop, box=block_box(b),
                                              conf=getattr(b, "confidence", None),
                                              label=label or None))
                        tops.append(block_top(b))
                        poly = getattr(b, "polygon", None)
                        if poly:
                            xs = [float(q[0]) * sx for q in poly]
                            ys = [float(q[1]) * sy for q in poly]
                            claimed.append((min(xs), min(ys), max(xs), max(ys)))
                    continue
                frag = getattr(b, "html", "")
                if not frag or getattr(b, "skipped", False) or getattr(b, "error", False):
                    continue
                items.append(PageItem(html=_to_xhtml(frag),
                                      is_caption=label in CAPTION_LABELS,
                                      box=block_box(b),
                                      conf=getattr(b, "confidence", None),
                                      label=label or None))
                tops.append(block_top(b))

            # Ruled boxes the layout never segmented, slotted in after the
            # text above them.
            for (x0, y0, x1, y1) in find_ruled_boxes(image, claimed):
                pad = 4
                crop = image.crop((max(0, x0 - pad), max(0, y0 - pad),
                                   min(image.width, x1 + pad),
                                   min(image.height, y1 + pad)))
                at = next((k for k, t in enumerate(tops) if t > y0), len(items))
                items.insert(at, PageItem(figure=crop, box=(
                    x0 / image.width, y0 / image.height,
                    x1 / image.width, y1 / image.height)))
                tops.insert(at, float(y0))
            pages.append(items)
        return pages


OCR_BACKENDS: dict[str, type[OCRBackend]] = {
    "surya": SuryaBackend,
}


def load_backend(name: str, langs: list[str]) -> OCRBackend:
    if name not in OCR_BACKENDS:
        sys.exit(f"There is no OCR backend called {name!r}. Surya is the "
                 f"one this pipeline reads with: everything it does beyond "
                 f"reading characters depends on the layout Surya returns.")
    try:
        return OCR_BACKENDS[name](langs)
    except ImportError as exc:
        sys.exit(f"OCR backend '{name}' is not installed: {exc}\nSee the header of this file for install commands.")
    except RuntimeError as exc:
        sys.exit(str(exc))


# ── Text reflow for EPUB ──────────────────────────────────────────────────────

def reflow_paragraphs(text: str) -> list[str]:
    """Join OCR'd lines back into paragraphs so the EPUB reflows properly."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    # A line noticeably shorter than typical usually ends a paragraph.

    typical = statistics.median(len(ln) for ln in lines)
    paragraphs: list[str] = []
    buf = ""

    for line in lines:
        if buf.endswith("-"):
            buf = buf[:-1] + line
        elif buf:
            buf += " " + line
        else:
            buf = line
        if len(line) < 0.75 * typical:
            paragraphs.append(buf)
            buf = ""

    if buf:
        paragraphs.append(buf)
    return paragraphs


def _ocr_one(image: Image.Image, backend: "OCRBackend") -> str:
    try:
        return _strip_tags(backend.run([image])[0]).strip()
    except Exception:
        return ""
