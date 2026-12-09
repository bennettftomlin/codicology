"""A PDF's pages as the images the recogniser reads: a scan's stored picture
taken out where it is the page, anything else rendered, each with sidecars
(text layer, born-digital mark, source); rendered in worker processes for a
long book; sideways pages of two-to-a-sheet scans noted for turning.
"""
from __future__ import annotations

import glob
import hashlib
import json
import numpy as np
import os
import re
import sys
from PIL import Image
from .cache import _as_formerly_written, _pixel_key, page_key
from .capture import split_spread
from .pdf_frame import native_orientation


def _union_fraction(boxes: list, pw: float, ph: float) -> float:
    """How much of the page the rectangles cover between them, overlap
    counted once."""
    area = max(1e-6, pw * ph)
    if not boxes:
        return 0.0
    xs = sorted({v for b in boxes for v in (b[0], b[2])})
    ys = sorted({v for b in boxes for v in (b[1], b[3])})
    covered = 0.0
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes):
                covered += (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j])
    # An image may hang over the page edge.
    return min(1.0, covered / area)


PAGE_PICTURE_MIN = 0.5      # of its page, for a picture to be the page


def _is_picture_of_itself(page) -> bool:
    """Whether everything this page prints sits inside a picture covering at
    least half of it: a scan, not a typeset page with a plate and caption.
    """
    import pypdfium2 as pdfium
    try:
        pw, ph = page.get_size()
        pictures, ink = [], []
        for o in page.get_objects():
            if not (isinstance(o, pdfium.PdfImage) or o.type in (1, 2)):
                continue                    # 1 is text, 2 a path
            b = o.get_bounds()
            b = (min(b[0], b[2]), min(b[1], b[3]),
                 max(b[0], b[2]), max(b[1], b[3]))
            (pictures if isinstance(o, pdfium.PdfImage) else ink).append(b)
    except Exception:
        return False
    if not pictures or max((b[2] - b[0]) * (b[3] - b[1]) for b in pictures) \
            < PAGE_PICTURE_MIN * pw * ph:
        return False
    pad = 2
    for b in ink:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not any(m[0] - pad <= cx <= m[2] + pad
                   and m[1] - pad <= cy <= m[3] + pad for m in pictures):
            return False
    return True


def _scanned_pages(doc) -> set:
    """The pages that are pictures of themselves, counted only where they are
    most of the book (a typeset book's cover is one too).

    A scan need not fill its page: one set inside its margins is still a
    scan, and treating its pages as typeset inserts the scan as artwork and
    trusts its OCR layer as the publisher's text.
    """
    found = {i for i, page in enumerate(doc) if _is_picture_of_itself(page)}
    return found if 2 * len(found) > len(doc) else set()


def _scans_are_spreads(doc, scanned: set) -> bool:
    """Whether a scanned book holds two pages to a sheet: most of its scans
    are wider than tall (see TURN_SPREAD_ASPECT)."""
    wide = 0
    for i in scanned:
        try:
            w, h = doc[i].get_size()
        except Exception:
            continue
        wide += w / max(1e-6, h) >= TURN_SPREAD_ASPECT
    return bool(scanned) and 2 * wide > len(scanned)


# Pages are rendered in worker processes for a long book. Each worker opens
# the PDF itself (pdfium is not safe to share) and writes byte-identical files.
#
# Plain subprocesses fed on stdin, not a multiprocessing pool: a pool
# re-imports the caller's main module, re-running a script with no
# __main__ guard.
PDF_POOL_MIN_PAGES = 24


PDF_POOL_WORKERS = 8


PDF_WORKERS_ENV = "CODICOLOGY_PDF_WORKERS"


_PDF_WORKER = (
    "import json, sys; sys.path.insert(0, sys.argv[1]); "
    "from {module} import _load_pdf_share; "
    "json.dump(_load_pdf_share(json.load(sys.stdin)), sys.stdout)")


# A scanned page printed sideways is read unreliably, so it is turned upright.
# Which way is up is tesseract's `--psm 0`; without tesseract nothing turns.
# Only a quarter turn either way, and only at TURN_MIN_CONFIDENCE.
#
# Only the body is turned: the running head and folio are printed upright and
# must stay so to be recognised as furniture. The page is read first as it
# lies, its furniture cut out and set back upright above and below, and the
# rest turned (turn_sideways_bodies).
#
# A two-page sheet is turned a page at a time, left page above right, so the
# left is read first. A single sideways page is left as it lies.
TURN_MIN_CONFIDENCE = 5.0


TURN_SPREAD_ASPECT = 1.15


TURN_CHECK_LONGEST = 2400       # pixels: the check needs no more than this


TURN_FURNITURE_PAD = 0.006      # of the sheet: room kept round a cut-out head


_TURNS = {90: Image.Transpose.ROTATE_270, 270: Image.Transpose.ROTATE_90}


def _which_way_up(im: "Image.Image") -> "tuple[int, float] | None":
    """How far tesseract's orientation check says to turn a picture
    clockwise to read it (0, 90, 180 or 270) and how sure it is. None where
    it cannot say: not installed, no type to judge by, a failed call."""
    import shutil
    import subprocess
    import tempfile
    if shutil.which("tesseract") is None:
        return None
    g = im.convert("L")
    scale = TURN_CHECK_LONGEST / max(g.size)
    if scale < 1:
        g = g.resize((max(1, int(g.width * scale)), max(1, int(g.height * scale))),
                     Image.LANCZOS)
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "page.png")
        g.save(f)
        try:
            r = subprocess.run(["tesseract", f, "-", "--psm", "0"],
                               capture_output=True, text=True, timeout=120,
                               env=dict(os.environ, OMP_THREAD_LIMIT="1"))
        except (OSError, subprocess.SubprocessError):
            return None
    said = r.stdout + r.stderr
    turn = re.search(r"Rotate: (\d+)", said)
    sure = re.search(r"Orientation confidence: ([\d.]+)", said)
    if not (turn and sure):
        return None
    return int(turn.group(1)), float(sure.group(1))


def _halves(im: "Image.Image") -> "list[tuple[Image.Image, int]]":
    """The two pages of a sheet, each with where it starts across the sheet;
    one part, the whole sheet, where no gutter divides it."""
    parts = split_spread(np.asarray(im.convert("RGB")),
                         min_aspect=TURN_SPREAD_ASPECT)
    if len(parts) != 2:
        return [(im.convert("RGB"), 0)]
    return [(Image.fromarray(parts[0]), 0),
            (Image.fromarray(parts[1]), im.width - parts[1].shape[1])]


def _sideways(im: "Image.Image", spread: bool, said: dict) -> "list[int] | None":
    """How far to turn each page of a sheet, left and right (0 where it reads
    as it lies); None where nothing is to be turned, it cannot be judged, or
    it is not a sheet of two pages. `said` holds what the check has already
    said of this picture, by half ("left", "right"), and gains what it says
    now."""
    def turn_of(part, name):
        if name not in said:
            got = _which_way_up(part)
            if got is None:
                return 0            # cannot say, and is asked again next time
            said[name] = list(got)
        turn, sure = said[name]
        return turn if turn in _TURNS and sure >= TURN_MIN_CONFIDENCE else 0

    if not spread or im.width / max(1, im.height) < TURN_SPREAD_ASPECT:
        return None                     # a single page is left as it lies
    halves = _halves(im)
    if len(halves) != 2:
        return None
    turns = [turn_of(h, n) for (h, _), n in zip(halves, ("left", "right"))]
    return turns if any(turns) else None


def _body_turned(im: "Image.Image", turns: "list[int]",
                 furniture: "list[tuple]") -> "Image.Image":
    """A sheet of two pages with the body of each sideways page turned to
    read, its furniture (boxes, as fractions of the sheet) set back upright
    above and below it as it was printed, and the left page above the
    right."""
    pad = TURN_FURNITURE_PAD
    out = []
    for (half, x0), turn in zip(_halves(im), turns):
        if not turn:
            out.append(half)
            continue
        w, h = half.size
        paper = tuple(int(v) for v in np.median(
            np.asarray(half).reshape(-1, 3), axis=0))
        body = half.copy()
        heads, feet = [], []
        for bx in furniture:
            l = bx[0] * im.width - x0
            r = bx[2] * im.width - x0
            if not (0 <= (l + r) / 2 < w):
                continue                # the other page's
            box = (max(0, int(l - pad * im.width)), max(0, int((bx[1] - pad) * im.height)),
                   min(w, int(r + pad * im.width)), min(h, int((bx[3] + pad) * im.height)))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            (heads if (box[1] + box[3]) / 2 < h / 2 else feet).append(
                (box[0], half.crop(box)))
            body.paste(paper, box)
        body = body.transpose(_TURNS[turn])

        def band(cuts):
            if not cuts:
                return None
            strip = Image.new("RGB", (body.width, max(c.height for _, c in cuts)), paper)
            for x, c in cuts:
                strip.paste(c, (min(max(0, int(x * body.width / w)),
                                    max(0, body.width - c.width)), 0))
            return strip
        parts = [p for p in (band(heads), body, band(feet)) if p is not None]
        page = Image.new("RGB", (body.width, sum(p.height for p in parts)), paper)
        y = 0
        for p in parts:
            page.paste(p, (0, y))
            y += p.height
        out.append(page)
    sheet = Image.new("RGB", (max(p.width for p in out),
                              sum(p.height for p in out)), "white")
    y = 0
    for p in out:                       # the left page above the right
        sheet.paste(p, (0, y))
        y += p.height
    return sheet


# What the check said of each scanned page, cached under the page's name. The
# raw answer is kept, not the decision, so TURN_MIN_CONFIDENCE can change
# without rechecking.
TURNS_SUFFIX = ".turns.json"


def load_turns(path: "str | None") -> dict:
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            return dict(json.load(fh).get("pages") or {})
    except (OSError, ValueError, AttributeError):
        return {}


def save_turns(path: "str | None", pages: dict) -> None:
    if not path:
        return
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"check": "tesseract --psm 0", "pages": pages}, fh,
                      sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        pass


def _note_sideways(out: str, spread: bool,
                   remembered: "dict | None") -> "dict | None":
    """How far to turn each page of a scanned sheet, or None. What the check
    said is left beside the image (.turn.json); nothing is turned here, that
    waits for the first reading (turn_sideways_bodies)."""
    try:
        name = page_key(out)
        said = dict((remembered or {}).get(name) or {})
        with Image.open(out) as im:
            im.load()
            turns = _sideways(im, spread, said)
    except Exception:
        return None
    if said:
        with open(out + ".turn.json", "w", encoding="utf-8") as fh:
            json.dump({"page": name, "said": said}, fh)
    return {"degrees": turns, "spread": True} if turns else None


def _load_pdf_page(doc, i: int, pdf_path: str, pages_dir: str,
                   is_scan: bool, former_keys: bool = False,
                   spreads: bool = False,
                   turns: "dict | None" = None) -> str:
    """Write page `i` of an open PDF as the image the recogniser will read,
    with its sidecars, and return the image's path. `spreads`: the book's
    scans hold two pages to a sheet (see TURN_SPREAD_ASPECT); `turns`, what
    the orientation check said of pages before (see TURNS_SUFFIX)."""
    import pypdfium2 as pdfium
    page = doc[i]
    stem = os.path.join(pages_dir, f"page_{i:04d}")
    images = [o for o in page.get_objects() if isinstance(o, pdfium.PdfImage)]
    pw_pt, ph_pt = page.get_size()
    out: str | None = None
    extracted = False
    if len(images) == 1:
        # The shortcut is only right when the one image is the page; a
        # born-digital page with one illustration would lose its vector text.
        try:
            # The size as recorded; get_bitmap() decodes the whole image.
            bm_w, bm_h = images[0].get_px_size()
            pw, ph = page.get_size()
            covers = (bm_w * bm_h) >= 0.5 * (pw / 72 * 150) * (ph / 72 * 150)
            # It must cover the page: a plate with a caption beside it
            # covers well under 0.97, a facsimile all of it.
            bounds = images[0].get_bounds()
            placed = (((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]))
                      / max(1e-6, pw * ph))
            covers = covers and placed >= 0.97
            # A facsimile has the page's shape; one large wide chart on a
            # born-digital page passes coverage but not shape.
            page_aspect = pw / max(1e-6, ph)
            img_aspect = bm_w / max(1e-6, bm_h)
            covers = covers and (
                0.8 <= img_aspect / max(1e-6, page_aspect) <= 1.25)
        except Exception:
            covers = False
        # A page placed by a flipping matrix is rendered: re-encoding a
        # turned copy would lose the original encoding, the shortcut's point.
        if covers and native_orientation(images[0]) == []:
            try:
                images[0].extract(stem)  # keeps the original encoding
                out = next(iter(sorted(glob.glob(stem + ".*"))), None)
                extracted = out is not None
            except Exception:
                out = None
            # A JPEG or JPEG 2000 comes out as the PDF's own bytes, which
            # name the page; anything else is re-encoded, so named for its
            # pixels (see page_key).
            if out and not out.lower().endswith((".jpg", ".jpeg", ".jp2")):
                try:
                    with Image.open(out) as im:
                        key = _pixel_key(im)
                    with open(out + ".key", "w", encoding="ascii") as fh:
                        fh.write(key)
                except Exception:
                    pass
    if out is None:
        # Several images, or none: render the whole page.
        # Lossless always: this raster is what the recogniser reads and what
        # figures fall back to, so any loss is permanent.
        out = stem + ".png"
        im = page.render(scale=300 / 72,
                         draw_annots=False).to_pil().convert("RGB")
        # Named from the pixels before writing, so the encoder may be quick.
        with open(out + ".key", "w", encoding="ascii") as fh:
            fh.write(_pixel_key(im))
        if former_keys:
            with open(out + ".key1", "w", encoding="ascii") as fh:
                fh.write(hashlib.sha256(_as_formerly_written(im)).hexdigest())
        im.save(out, "PNG", dpi=(300, 300), compress_level=1)
    # A sideways page is noted here and turned once read as it lies (see
    # turn_sideways_bodies); after turning, nothing may be asked of the PDF
    # by position on it.
    sideways = _note_sideways(out, spreads, turns) if (is_scan and spreads) else None
    # The text layer rides along as a witness, never as content: a reading
    # sharing almost no vocabulary with it has invented something.
    try:
        layer = page.get_textpage().get_text_bounded().strip()
    except Exception:
        layer = ""
    if layer:
        with open(out + ".layer.txt", "w", encoding="utf-8") as fh:
            fh.write(layer)
        # Born-digital or somebody else's OCR decides whether this layer may
        # correct our words or only bear witness. A scan has a picture of the
        # whole page behind its text; a born-digital page does not. The
        # union of images is measured, not the largest, since a scan may be
        # stored as tiles or MRC layers. Errs toward scan: calling a scan
        # born-digital lets foreign OCR rewrite the author.
        boxes = []
        for o in images:
            try:
                b = o.get_bounds()
                boxes.append((min(b[0], b[2]), min(b[1], b[3]),
                              max(b[0], b[2]), max(b[1], b[3])))
            except Exception:
                pass
        behind = _union_fraction(boxes, pw_pt, ph_pt)
        # Nor need the picture reach the edges: a scan inside its margins
        # is caught by is_scan, judged from the whole book.
        if not extracted and behind < 0.9 and not is_scan:
            open(out + ".native", "w").close()
    # Where this page came from, so a figure can be taken from the PDF
    # itself rather than cropped from the resampled raster.
    try:
        with open(out + ".source.json", "w") as fh:
            json.dump({"pdf": os.path.abspath(pdf_path), "page": i,
                       "facsimile": bool(extracted),
                       "scan": is_scan,
                       **({"sideways": sideways} if sideways else {})}, fh)
    except OSError:
        pass

    return out


def _load_pdf_share(job: dict) -> dict:
    """A worker's share of a PDF: the pages it was dealt, by index. Returns
    each page's file name."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(job["pdf"])
    scanned = set(job["scanned"])
    try:
        return {str(i): os.path.basename(
                    _load_pdf_page(doc, i, job["pdf"], job["dir"], i in scanned,
                                   job.get("former_keys", False),
                                   job.get("spreads", False),
                                   job.get("turns")))
                for i in job["pages"]}
    finally:
        try:
            doc.close()
        except Exception:
            pass


def _load_pdf_pages_in_workers(pdf_path: str, pages_dir: str, n_pages: int,
                               scanned: set, workers: int,
                               former_keys: bool = False,
                               spreads: bool = False,
                               turns: "dict | None" = None) -> "list[str] | None":
    """Render a PDF's pages across `workers` processes. None if any of them
    failed, and the caller renders the book itself."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    argv = [sys.executable, "-c", _PDF_WORKER.format(module=__name__),
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    # Dealt round, not cut into runs: plates sit together and are slow.
    jobs = [json.dumps({"pdf": pdf_path, "dir": pages_dir,
                        "pages": list(range(k, n_pages, workers)),
                        "scanned": sorted(scanned),
                        "former_keys": former_keys, "spreads": spreads,
                        "turns": turns or {}})
            for k in range(workers)]

    def run(job: str) -> "dict | None":
        try:
            done = subprocess.run(argv, input=job, capture_output=True,
                                  text=True)
            return json.loads(done.stdout) if done.returncode == 0 else None
        except (OSError, ValueError):
            return None

    with ThreadPoolExecutor(max_workers=workers) as waiting:
        shares = list(waiting.map(run, jobs))
    names: dict = {}
    for share in shares:
        if share is None:
            return None
        names.update(share)
    if len(names) != n_pages:
        return None
    return [os.path.join(pages_dir, names[str(i)]) for i in range(n_pages)]


def _pdf_pool_workers(n_pages: int) -> int:
    """How many processes to render with: one means stay in this one."""
    if n_pages < PDF_POOL_MIN_PAGES:
        return 1
    # Lets concurrent builds limit how many workers each starts.
    most = PDF_POOL_WORKERS
    said = os.environ.get(PDF_WORKERS_ENV, "")
    if said.isdigit() and int(said) >= 1:
        most = min(most, int(said))
    return max(1, min(most, os.cpu_count() or 1))


def load_pages_from_pdf(pdf_path: str, pages_dir: str,
                        former_keys: bool = False,
                        turns_path: "str | None" = None) -> list[str]:
    """Take the page images back out of a PDF this script wrote earlier,
    extracting the embedded image rather than re-encoding it.

    `former_keys` also leaves each rendered page's name under the old cache
    keying (see page_key); it is slower, so asked for only when needed.
    `turns_path` is where the sideways check's answers are kept (see
    TURNS_SUFFIX).
    """
    try:
        import pypdfium2 as pdfium
    except ImportError:
        sys.exit("--pages-from needs pypdfium2: pip install pypdfium2")

    doc = pdfium.PdfDocument(pdf_path)
    scanned = _scanned_pages(doc)
    n_pages = len(doc)
    spreads = _scans_are_spreads(doc, scanned)
    turns = load_turns(turns_path) if spreads else {}
    page_paths: list[str] = []
    workers = _pdf_pool_workers(n_pages)
    if workers > 1:
        page_paths = _load_pdf_pages_in_workers(pdf_path, pages_dir, n_pages,
                                                scanned, workers, former_keys,
                                                spreads, turns)
        if page_paths is None:
            print("  [~] a page-rendering worker failed; rendering the pages "
                  "one at a time instead")
            workers = 1
    if workers == 1:
        page_paths = [_load_pdf_page(doc, i, pdf_path, pages_dir, i in scanned,
                                     former_keys, spreads, turns)
                      for i in range(n_pages)]

    if not page_paths:
        sys.exit(f"No pages found in {pdf_path}")
    if spreads:
        learned, upright = dict(turns), []
        for k, p in enumerate(page_paths):
            try:
                with open(p + ".turn.json", encoding="utf-8") as fh:
                    said = json.load(fh)
                learned[said["page"]] = said["said"]
            except (OSError, ValueError, KeyError):
                pass
            try:
                with open(p + ".source.json", encoding="utf-8") as fh:
                    how = json.load(fh).get("sideways")
                if how:
                    upright.append(f"{k + 1} ({'/'.join(map(str, how['degrees']))})")
            except (OSError, ValueError):
                pass
        if learned != turns:
            save_turns(turns_path, learned)
        if upright:
            print(f"  printed sideways, to be turned once read as they lie: "
                  f"page(s) {', '.join(upright)}")
    print(f"  {len(page_paths)} pages loaded from {pdf_path}")
    return page_paths
