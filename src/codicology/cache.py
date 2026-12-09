"""The OCR cache: what the recogniser made of each page, filed under the page
picture's own name (its pixels, not its file's bytes), so a rebuild reads
nothing it has read before.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import re
import zlib
from PIL import Image
from .backends import OCR_BACKENDS
from . import switches
from .model import PageItem


# Pages read between checkpoints, so an interrupted run loses minutes.
CACHE_CHECKPOINT_PAGES = 25


# Bumped when a reading gains something downstream depends on. A page below
# the mark is re-read once and stamped current.
CACHE_VERSION = 4


# ── what a page's reading is filed under ─────────────────────────────────────
#
# A PNG is filed under its pixels, not its bytes: we encoded it ourselves, so
# its bytes would change with Pillow's zlib. Anything else (a JPEG lifted from
# a PDF, a photograph) is filed under its bytes, since a JPEG does not decode
# identically everywhere. Readings under the old byte names are refiled the
# first time their page is asked for.
PAGE_KEYING = 2


_PAGE_KEY = re.compile(r"[0-9a-f]{64}")


def _pixel_key(im: Image.Image) -> str:
    """A name for an image that depends on nothing but what it shows."""
    if im.mode not in ("1", "L", "RGB"):
        im = im.convert("RGB")
    digest = hashlib.sha256(
        f"codicology page {im.mode} {im.width}x{im.height}\n".encode("ascii"))
    digest.update(im.tobytes())
    return digest.hexdigest()


def _key_beside(page_path: str, suffix: str) -> "str | None":
    """A key the page loader left in a sidecar, if it left one."""
    try:
        with open(page_path + suffix, encoding="ascii") as fh:
            said = fh.read().strip()
    except (OSError, ValueError):
        return None
    return said if _PAGE_KEY.fullmatch(said) else None


def _bytes_key(page_path: str) -> str:
    with open(page_path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def page_key(page_path: str) -> str:
    """The name a page's reading is filed under."""
    said = _key_beside(page_path, ".key")
    if said:
        return said
    if page_path.lower().endswith(".png"):
        try:
            with Image.open(page_path) as im:
                return _pixel_key(im)
        except Exception:
            pass
    return _bytes_key(page_path)


def _as_formerly_written(im: Image.Image) -> bytes:
    """The PNG the loader used to write for a rendered page, whose bytes
    were the page's name."""
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG", dpi=(300, 300))
    return buf.getvalue()


def former_page_key(page_path: str) -> str:
    """The name a page's reading had when readings were filed under bytes."""
    said = _key_beside(page_path, ".key1")
    if said:
        return said
    try:
        with open(page_path + ".source.json") as fh:
            rendered = not json.load(fh).get("facsimile", True)
    except (OSError, ValueError):
        rendered = False
    if rendered:        # the file on disk is no longer the one that was hashed
        with Image.open(page_path) as im:
            return hashlib.sha256(_as_formerly_written(im)).hexdigest()
    return _bytes_key(page_path)


def _taken_as_empty(page_path: str) -> "list[PageItem]":
    """A --read-as-empty page, unread: its one picture where it carries ink,
    else nothing, so it is dropped as blank."""
    from .guards import PHANTOM_CORE_INK, _page_core_ink, _page_picture
    ink = _page_core_ink(page_path)
    if ink is None or ink < PHANTOM_CORE_INK:
        return []
    picture = _page_picture(page_path)
    return [picture] if picture is not None else []


class OCRCache:
    """What the OCR engine made of each page, keyed on the page image (see
    page_key) and tagged with the engine, so a re-crop or another backend
    misses. Languages join the tag only where they steer the reading: a
    mismatched tag loads nothing and is overwritten by the next save.
    """

    def __init__(self, path: str, backend_name: str, langs: list[str],
                 serve_stale: bool = False) -> None:
        self.path = path
        blind = getattr(OCR_BACKENDS.get(backend_name), "language_blind", False)
        self.tag = (backend_name if blind
                    else f"{backend_name}|{','.join(langs)}")
        self.entries: dict[str, list[dict]] = {}
        # entries still filed under a file's bytes
        self.by_bytes: set[str] = set()
        self.refiled = 0
        self._key_memo: dict = {}
        self.hits = 0
        self.stale = 0
        self.layer_served: list[str] = []   # pages remembered as unreadable
        self.serve_stale = serve_stale
        self.dirty = False
        self.unsaved = 0
        if os.path.exists(path):
            try:
                with gzip.open(path, "rt", encoding="utf-8") as fh:
                    stored = json.load(fh)
                was = stored.get("tag") or ""
                if was == self.tag or (
                        blind and was.split("|", 1)[0] == backend_name):
                    # Keep the file's own tag, so older builds still read it.
                    self.tag = was
                    self.entries = stored.get("pages", {})
                    self.by_bytes = (
                        set(stored.get("by_bytes", ())) & set(self.entries)
                        if stored.get("keying") == PAGE_KEYING
                        else set(self.entries))
            except (OSError, ValueError, KeyError, EOFError, zlib.error):
                # an unreadable or truncated cache is a cold cache, not an error
                self.entries, self.by_bytes = {}, set()

    def _key(self, page_path: str) -> str:
        st = os.stat(page_path)
        memo = self._key_memo.get(page_path)
        if memo and memo[0] == (st.st_mtime_ns, st.st_size):
            return memo[1]
        digest = page_key(page_path)
        self._key_memo[page_path] = ((st.st_mtime_ns, st.st_size), digest)
        return digest

    @staticmethod
    def filed_by_bytes(path: str) -> bool:
        """Whether the cache at `path` predates pixel names, so every page's
        old name will be wanted. Read from its first bytes, not loaded."""
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                head = fh.read(200)
        except (OSError, ValueError, EOFError):
            return False
        return bool(head) and '"keying"' not in head

    def _entry(self, page_path: str):
        """The page's entry, refiled under its present name if it was still
        under its old one."""
        key = self._key(page_path)
        entry = self.entries.get(key)
        if entry is not None:
            if key in self.by_bytes:
                self.by_bytes.discard(key)
                self.dirty = True
            return entry
        if not self.by_bytes:
            return None
        was = former_page_key(page_path)
        if was not in self.by_bytes:
            return None
        entry = self.entries[key] = self.entries.pop(was)
        self.by_bytes.discard(was)
        self.refiled += 1
        self.dirty = True
        return entry

    def get(self, page_path: str) -> list[PageItem] | None:
        entry = self._entry(page_path)
        if entry is None:
            stem = os.path.splitext(os.path.basename(page_path))[0]
            if stem in switches.READ_AS_EMPTY:
                if stem not in switches.TAKEN_AS_EMPTY:
                    switches.TAKEN_AS_EMPTY.append(stem)
                return _taken_as_empty(page_path)
            return None
        # An entry below CACHE_VERSION lacks what downstream expects: re-read.
        # The version stamp, not the labels, is what makes this converge.
        version = entry.get("v", 0) if isinstance(entry, dict) else 0
        if version < CACHE_VERSION and not self.serve_stale:
            self.stale += 1
            return None
        raw = entry["items"] if isinstance(entry, dict) else entry
        self.hits += 1
        items = []
        for it in raw:
            fig = None
            if it.get("fig"):
                fig = Image.open(io.BytesIO(base64.b64decode(it["fig"])))
                fig.load()
            items.append(PageItem(html=it.get("html", ""), figure=fig,
                                  is_caption=it.get("cap", False),
                                  is_furniture=it.get("furn", False),
                                  box=tuple(it["box"]) if it.get("box") else None,
                                  conf=it.get("conf"),
                                  label=it.get("lab")))
        if isinstance(entry, dict) and entry.get("outcome") == "layer":
            # A page the reader could not give (see put): its own text layer
            # stands in, as in the build that read it.
            from .guards import _native_layer_body
            served = _native_layer_body(page_path) or []
            items += served
            self.layer_served.append(os.path.basename(page_path))
            print(f"    [~] {os.path.basename(page_path)}: remembered as a page "
                  f"the reader cannot give — "
                  + ("its own text layer stands in" if served else
                     "left without its text, as when it was read"))
        return items

    def knows_furniture(self, page_path: str) -> bool:
        """Whether this entry was written by a version that keeps running heads."""
        entry = self._entry(page_path)
        if entry is None:
            return os.path.splitext(os.path.basename(page_path))[0] in switches.READ_AS_EMPTY
        return isinstance(entry, dict)

    def put(self, page_path: str, items: list[PageItem],
            outcome: "str | None" = None) -> None:
        """Keep a page's reading. `outcome` "layer" records that the reader
        could not give this page, so a later build serves its text layer
        without asking again; see _read_pages_resiliently."""
        raw = []
        for it in items:
            enc = None
            if it.figure is not None:
                buf = io.BytesIO()
                # High quality: it is re-encoded on the way out, and two lossy
                # passes show on a halftone.
                it.figure.convert("RGB").save(buf, "JPEG", quality=97)
                enc = base64.b64encode(buf.getvalue()).decode("ascii")
            raw.append({"html": it.html, "fig": enc, "cap": it.is_caption,
                        "furn": it.is_furniture,
                        "box": list(it.box) if it.box else None,
                        "conf": it.conf, "lab": it.label})
        entry = {"v": CACHE_VERSION, "items": raw}
        if outcome:
            entry["outcome"] = outcome
        self.entries[self._key(page_path)] = entry
        self.dirty = True
        self.unsaved += 1
        if self.unsaved >= CACHE_CHECKPOINT_PAGES:
            self.save()

    def save(self) -> None:
        if not self.dirty:
            return
        self.unsaved = 0
        tmp = self.path + ".tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump({"tag": self.tag, "keying": PAGE_KEYING,
                       "by_bytes": sorted(self.by_bytes),
                       "pages": self.entries}, fh)
        os.replace(tmp, self.path)  # never leave a half-written cache behind
        self.dirty = False
