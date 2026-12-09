"""Pages from photographs and patches: photograph folders (HEIC too) read in
shooting order, bursts grouped to the best frame, patch photographs swapped
in, scans dewarped, and durable page names.
"""
from __future__ import annotations

import cv2
import glob
import json
import numpy as np
import os
import re
import sys
from PIL import Image, ImageOps
from . import rectify as _rectify
from .capture import _cluster_cut, _frame_score, _thumb, capture_pages, rotate_image


# ── Main pipeline ─────────────────────────────────────────────────────────────

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".webp", ".bmp")


_HEIF_READY = False


def read_image(path: str) -> np.ndarray | None:
    """One photograph as a BGR array. OpenCV cannot open HEIC, so that falls
    back to Pillow with pillow-heif."""
    img = cv2.imread(path)
    if img is not None:
        return img
    global _HEIF_READY
    if not _HEIF_READY:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            print("  [!] cannot read HEIC/HEIF without pillow-heif: "
                  "pip install 'pillow-heif<1.0'")
            return None
        _HEIF_READY = True
    try:
        with Image.open(path) as im:
            # Honour the EXIF orientation, so --rotate only concerns the book.
            return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert("RGB")),
                                cv2.COLOR_RGB2BGR)
    except (OSError, ValueError) as exc:
        print(f"  [!] unreadable image {os.path.basename(path)}: {exc}")
        return None


def collect_image_paths(spec: str) -> list[str]:
    """The photographs to read, sorted by name: cameras number files in
    shutter order, and EXIF timestamps are less trustworthy."""
    if os.path.isdir(spec):
        names = [os.path.join(spec, n) for n in os.listdir(spec)]
    else:
        names = glob.glob(spec)
    paths = sorted(p for p in names
                   if os.path.isfile(p) and p.lower().endswith(IMAGE_SUFFIXES))
    if not paths:
        sys.exit(f"No images found in {spec} "
                 f"(looking for {', '.join(IMAGE_SUFFIXES)})")
    return paths


def group_burst(paths: list[str], threshold: float | None = None) -> list[list[int]]:
    """Group consecutive photographs of the same page (a burst), so the best
    of each can be kept. One photograph per page gives single-image groups.
    """
    thumbs = []
    for p in paths:
        img = read_image(p)
        thumbs.append(None if img is None else _thumb(img))
    diffs = [float(np.abs(b - a).mean()) if (a is not None and b is not None) else 255.0
             for a, b in zip(thumbs, thumbs[1:])]
    if not diffs:
        return [[0]] if paths else []
    if threshold is None:
        # Otsu always returns a cut, even for one cluster (one photograph per
        # page); with no real gap, group nothing.
        threshold = _cluster_cut(diffs)
        if not np.isfinite(threshold):
            threshold = 0.0
    groups, cur = [], [0]
    for i, d in enumerate(diffs, start=1):
        if d < threshold:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return groups


def _prepare_page_image(img: np.ndarray, min_area_ratio: float, rotate: int,
                        no_warp: bool, enhance: bool, deskew: bool,
                        dewarp: bool = False,
                        workdir: str | None = None) -> np.ndarray:
    """Put one image through the same treatment a captured page receives;
    with dewarp and a workdir, the full geometry ladder."""
    if rotate:
        img = rotate_image(img, rotate)
    if no_warp and not enhance and not deskew:
        return img
    parts, _info = capture_pages(img, rectify=not no_warp, enhance=enhance,
                                 deskew=deskew, split_spreads=False,
                                 workdir=workdir if dewarp else None,
                                 min_area_ratio=min_area_ratio)
    return parts[0]


def load_patches(spec: str) -> dict[str, str]:
    """Replacement sources for named pages: {"r060p1": "photos/folio60.jpg", ...}

    Accepts a JSON file of that shape, or inline "id=path" pairs.
    """
    if os.path.isfile(spec):
        try:
            with open(spec) as fh:
                loaded = json.load(fh)
        except (OSError, ValueError) as exc:
            sys.exit(f"--patch could not read {spec}: {exc}")
        if not isinstance(loaded, dict):
            sys.exit(f"--patch expects an object of page-id → file, in {spec}")
        patches = {str(k): str(v) for k, v in loaded.items()}
    else:
        patches = {}
        for tok in re.split(r"[,\s]+", spec.strip()):
            if not tok:
                continue
            if "=" not in tok:
                sys.exit(f"--patch wants id=file pairs or a JSON file, got: {tok}")
            k, val = tok.split("=", 1)
            patches[k.strip()] = val.strip()

    for k, val in patches.items():
        if not k.strip():
            sys.exit("--patch: a patch is named for an empty page")
        if not os.path.exists(val):
            sys.exit(f"--patch: no such file for {k}: {val}")
    return patches


def _patch_frames(path: str) -> list[np.ndarray]:
    """Every usable frame of a patch source — a still, or the frames of a clip."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".mov", ".mp4", ".m4v", ".avi", ".mkv"}:
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        return frames
    img = read_image(path)
    return [img] if img is not None else []


def apply_patches(page_paths: list[str], page_ids: list[str] | None,
                  patches: dict[str, str], pages_dir: str,
                  min_area_ratio: float, rotate: int, no_warp: bool,
                  enhance: bool, deskew: bool) -> int:
    """Swap in re-shot sources for the pages named, in place, through the same
    capture path; from a clip, the stillest frame wins."""
    applied = 0
    for sel, src in patches.items():
        try:
            idx = resolve_selector(sel, page_ids)
        except ValueError as exc:
            sys.exit(f"--patch {sel}: {exc}")
        if not 0 <= idx < len(page_paths):
            sys.exit(f"--patch {sel}: outside this book (0-{len(page_paths) - 1})")
        frames = _patch_frames(src)
        if not frames:
            print(f"  [!] --patch {sel}: no readable image in {src}")
            continue
        if len(frames) > 1:
            scored = [(_frame_score(f)[0], i) for i, f in enumerate(frames)]
            best = max(scored)[1]
            print(f"    {sel}: {len(frames)} frames from {os.path.basename(src)}, "
                  f"keeping #{best}")
            frame = frames[best]
        else:
            frame = frames[0]
        img = _prepare_page_image(frame, min_area_ratio, rotate, no_warp,
                                  enhance, deskew, dewarp=deskew,
                                  workdir=pages_dir)
        out = os.path.join(pages_dir, f"patch_{idx:04d}.jpg")
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(
            out, "JPEG", quality=92, dpi=(300, 300)
        )
        page_paths[idx] = out
        applied += 1
        label = f"#{idx}" + (f" ({page_ids[idx]})" if page_ids else "")
        print(f"  Patched page {label} ← {src}")
    return applied


def pages_from_images(
    image_paths: list[str], pages_dir: str, min_area_ratio: float, rotate: int,
    no_warp: bool, enhance: bool, deskew: bool, split_spreads: bool,
    burst_threshold: float | None = None, dewarp: bool = True,
) -> tuple[list[str], list[str]]:
    """Build the book from photographs rather than from a video."""
    groups = group_burst(image_paths, burst_threshold)
    multi = sum(1 for g in groups if len(g) > 1)
    print(f"  {len(image_paths)} photographs → {len(groups)} pages"
          + (f" ({multi} taken as bursts, keeping the best of each)" if multi else ""))

    page_paths: list[str] = []
    page_ids: list[str] = []
    n_rectified = n_split = n_no_model = 0
    refused: list[tuple[str, int, int]] = []
    for group in groups:
        best_path, best_score = image_paths[group[0]], None
        if len(group) > 1:
            for i in group:
                img = read_image(image_paths[i])
                if img is None:
                    continue
                score = _frame_score(rotate_image(img, rotate) if rotate else img)[0]
                if best_score is None or score > best_score:
                    best_path, best_score = image_paths[i], score
        img = read_image(best_path)
        if img is None:
            print(f"  [!] unreadable image, skipped: {best_path}")
            continue
        if rotate:
            img = rotate_image(img, rotate)
        stem = os.path.splitext(os.path.basename(best_path))[0]
        parts, info = capture_pages(img, rectify=not no_warp and dewarp,
                                    enhance=enhance, deskew=deskew,
                                    split_spreads=split_spreads, workdir=pages_dir,
                                    min_area_ratio=min_area_ratio)
        n_rectified += info["rectified"]
        n_split += info["split"]
        if info["kept_photo"] == "no rectifier":
            n_no_model += 1
        elif info["kept_photo"]:
            refused.append((stem, *info["kept_photo"]))
        for part_idx, part in enumerate(parts):
            out = os.path.join(pages_dir, f"page_{len(page_paths):04d}.jpg")
            Image.fromarray(cv2.cvtColor(part, cv2.COLOR_BGR2RGB)).save(
                out, "JPEG", quality=92, dpi=(300, 300)
            )
            page_paths.append(out)
            page_ids.append(page_id(stem, part_idx))

    print(f"  {len(page_paths)} pages kept; {n_rectified} photograph(s) "
          f"flattened by the rectifier")
    if n_split:
        print(f"  {n_split} two-page spreads split at the gutter")
    _report_kept_photos(n_no_model, refused)
    return page_paths, page_ids


def _report_kept_photos(n_no_model: int, refused: list) -> None:
    """Say which shots were kept as photographed, and why."""
    if n_no_model:
        print(f"  [!] {n_no_model} photograph(s) kept as shot — the page "
              f"rectifier is not available ({_rectify.unavailable_reason()}); "
              f"pip install 'codicology[geometry]' flattens them")
    for stem, before, after in refused:
        print(f"  [!] {stem}: the rectified sheet read {after} words where the "
              f"photograph read {before} — kept the photograph; look at this page")


def dewarp_scan_pages(page_paths: list[str], pages_dir: str) -> None:
    """Opt-in geometry for a third-party scan loaded with --pages-from:
    deskew, line-model dewarp and the cubic sheet, but no crop.

    Off by default: pages this script wrote must not be warped twice, and
    changed pixels invalidate their OCR cache entries.
    """
    n_rectified = n_no_model = 0
    refused: list[tuple[str, int, int]] = []
    for path in page_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        parts, info = capture_pages(img, rectify=True, enhance=False, deskew=True,
                                    split_spreads=False, workdir=pages_dir)
        n_rectified += info["rectified"]
        if info["kept_photo"] == "no rectifier":
            n_no_model += 1
        elif info["kept_photo"]:
            refused.append((os.path.basename(path), *info["kept_photo"]))
        out = parts[0]
        if out is not img:
            if path.lower().endswith((".jpg", ".jpeg")):
                cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                cv2.imwrite(path, out)
    print(f"  scan geometry: {n_rectified} page(s) flattened by the rectifier "
          f"and levelled")
    _report_kept_photos(n_no_model, refused)


# Page position is not a durable name: re-extraction can change how many parts
# a run splits into and shift every later index. The source run and part do not.
POSITIONAL = re.compile(r"^\d+$")


def page_id(source: int | str, part: int) -> str:
    """A durable name for a page: its still-run ordinal (video) or file stem
    (photographs), and which part of it."""
    stem = f"r{source:03d}" if isinstance(source, int) else source
    return f"{stem}p{part}"


def resolve_selector(tok: str, page_ids: list[str] | None) -> int:
    """A page named either by position in the book, or by where it came from."""
    tok = tok.strip()
    if POSITIONAL.match(tok):
        return int(tok)
    if not page_ids:
        raise ValueError(
            f"'{tok}' names a page by source, but no page map is available. "
            "Extract from video or images (either writes one), or pass --page-map."
        )
    try:
        return page_ids.index(tok)
    except ValueError:
        raise ValueError(f"no page {tok} in this book") from None


def load_page_map(path: str) -> list[str] | None:
    """Page ids written beside a raw PDF by an earlier extraction, if present."""
    for cand in (path + ".pages.json", os.path.splitext(path)[0] + ".pages.json"):
        if os.path.exists(cand):
            try:
                with open(cand) as fh:
                    ids = json.load(fh).get("page_ids")
                if isinstance(ids, list) and ids:
                    print(f"  Page map: {cand} ({len(ids)} ids)")
                    return [str(i) for i in ids]
            except (OSError, ValueError):
                pass
    return None
