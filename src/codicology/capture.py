"""Pages out of video and photographs: choosing the still frames, finding the
page in each, flattening it, cutting a spread at its gutter, straightening
and cleaning it. Nothing here reads text.
"""
from __future__ import annotations

import cv2
import numpy as np
import os
import shutil
from PIL import Image, ImageEnhance
from . import rectify as _rectify


# ── Frame extraction ──────────────────────────────────────────────────────────

def _sharpness(frame: np.ndarray, width: int = 480) -> float:
    """Blur score on a downscaled copy — only relative values matter, and this is much faster."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, max(1, int(h * width / w))))
    return blur_score(small)


def _frame_score(frame: np.ndarray, width: int = 480) -> tuple[float, float]:
    """Rank frames within one still stretch. Returns (score, true sharpness).

    Discounted by skin over the page: a hand pressed flat photographs sharper
    than the page released a moment later.
    """
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, max(1, int(h * width / w))))
    sharp = blur_score(small)

    # Look for the hand only over the page's middle: the hands holding the
    # book are at the edges of every frame.
    sh, sw = small.shape[:2]
    middle = _skin_mask(small)[int(sh * 0.18):int(sh * 0.82),
                               int(sw * 0.20):int(sw * 0.80)]
    hand = float((middle > 0).mean())
    return sharp * max(0.0, 1.0 - HAND_PENALTY * hand), sharp


# ── Blur detection ────────────────────────────────────────────────────────────

def blur_score(image: np.ndarray) -> float:
    """Laplacian variance — higher means sharper."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ── Page detection & perspective correction ───────────────────────────────────

def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order four points: top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)],
    ], dtype=np.float32)


DETECT_WIDTH = 1000


# A column this much darker than the page counts as the spine shadow;
# anything shallower is noise.
GUTTER_MIN_DEPTH = 30.0


# Columns above this fraction of the page's own brightness are page rather than
# the surface behind it.
PAGE_LEVEL_RATIO = 0.6


# Horizontal strips the gutter search profiles independently, so a photograph
# darkening only some strips is not taken for the spine.
GUTTER_STRIPS = 4


# Hand pixels in YCrCb: chroma separates skin from page and desk far better
# than brightness.
SKIN_LO = (0, 135, 85)


SKIN_HI = (255, 180, 135)


# How far off an edge a contour point may sit and still be fitted to it, as a
# fraction of the page's short side.
EDGE_BAND = 0.06


# How heavily a hand across the page discounts a frame's score: a fingered
# frame scores about half a clear one (fingers cover 5-7% of the frame's
# middle, a clear page none). A page is never dropped for this.
HAND_PENALTY = 8.0


# How many of a still stretch's best-scoring frames stay eligible, so a
# detectable frame is usually among them.
CANDIDATE_POOL = 6


# Unsteadiness above which a frame is ghosted (clean frames measured up to
# 2.52, ghosted ones from 2.73). Far stricter than the
# run-splitting threshold, which only decides when a page stopped moving.
QUIET_GATE = 2.5


# How many least-moving frames to keep for holds where nothing clears
# QUIET_GATE.
QUIET_POOL = 5


# Frames this early in a still stretch are excluded from the settled pool
# (see select_page_frames), to clear a hand still withdrawing.
SETTLE_MARGIN = 5


# Text deskew searches to 15 degrees; below a quarter degree rotating buys
# nothing.
DESKEW_WIDTH = 600


DESKEW_MAX_DEG = 15.0


DESKEW_STEP_DEG = 0.25


DESKEW_MIN_DEG = 0.25


DESKEW_MIN_INK = 0.008


# Roughly a text stroke's thickness at DESKEW_WIDTH; anything broader than this
# is page furniture or the desk, not a letter.
DESKEW_STROKE = 9


# How much the best angle must beat the median before the page is believed
# to have text lines; artwork with print at many angles falls below it.
DESKEW_PEAK_RATIO = 1.80


def _quad_from_contour(contour: np.ndarray) -> np.ndarray:
    """Reduce a contour to four corners: progressively coarser simplification,
    then the minimum-area rotated rectangle."""
    peri = cv2.arcLength(contour, True)
    for frac in (0.02, 0.04, 0.06, 0.08, 0.12):
        approx = cv2.approxPolyDP(contour, frac * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)


def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Pixels that look like the reader's hand rather than paper."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, SKIN_LO, SKIN_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2)


def _corners_from_edges(contour: np.ndarray) -> np.ndarray | None:
    """Corners as the intersections of Huber-fitted lines along the page's
    four edges, so a hand over an edge barely moves them and a hidden corner
    is recovered."""
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)
    box = _order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))
    short = min(np.linalg.norm(box[1] - box[0]), np.linalg.norm(box[3] - box[0]))
    if short < 1.0:
        return None

    edges = []
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        span = np.linalg.norm(b - a)
        along = (b - a) / (span + 1e-9)
        normal = np.array([-along[1], along[0]], dtype=np.float32)
        offset = np.abs((hull - a) @ normal)
        travel = (hull - a) @ along
        near = hull[(offset < short * EDGE_BAND)
                    & (travel > -short * 0.05)
                    & (travel < span + short * 0.05)]
        if len(near) < 8:
            edges.append((a, along))  # too little of this edge in view
            continue
        vx, vy, x0, y0 = cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        edges.append((np.array([x0, y0], np.float32), np.array([vx, vy], np.float32)))

    corners = []
    for i in range(4):
        (p1, d1), (p2, d2) = edges[i - 1], edges[i]
        basis = np.array([d1, -d2], dtype=np.float32).T
        if abs(float(np.linalg.det(basis))) < 1e-6:
            return None  # parallel edges cannot meet
        t = np.linalg.solve(basis, p2 - p1)
        corners.append(p1 + t[0] * d1)
    return _order_corners(np.array(corners, dtype=np.float32))


def detect_page(image: np.ndarray, min_area_ratio: float = 0.15) -> np.ndarray | None:
    """The page (or two-page spread) in the frame as ordered (4, 2) float32
    corners in source coordinates, or None. Used to score frames and to tell
    a page from bare desk; the rectifier, not this, flattens the page.
    """
    quads = detect_page_quads(image, min_area_ratio)
    if not quads:
        return None
    return quads[0]


def detect_page_quads(image: np.ndarray,
                      min_area_ratio: float = 0.15) -> "list[np.ndarray]":
    """The page quads in the frame, in reading order; [] when none is found.
    Detection runs on a downscaled copy.
    """
    h, w = image.shape[:2]
    scale = DETECT_WIDTH / float(w) if w > DETECT_WIDTH else 1.0
    small = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1.0 else image

    sh, sw = small.shape[:2]
    min_area = sw * sh * min_area_ratio
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Skin is as bright as paper, so a hand would join the page's blob.
    hands = _skin_mask(small)

    # Otsu first: a lit page on a dark surface gives one solid blob. Canny
    # fragments on paper texture; adaptive finds every letter.
    strategies = [
        cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.dilate(cv2.Canny(blurred, 50, 150), np.ones((3, 3), np.uint8), iterations=1),
        cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 11, 2),
    ]

    for mask in strategies:
        mask = mask.copy()
        mask[hands > 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ranked = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
        for contour in ranked:
            if cv2.contourArea(contour) < min_area:
                break
            quad = _corners_from_edges(contour)
            if quad is None or cv2.contourArea(quad) < min_area:
                quad = _quad_from_contour(contour)
                if cv2.contourArea(quad) < min_area:
                    continue
            return [_order_corners(quad) / scale]
    return []


def rotate_image(image: np.ndarray, degrees: int) -> np.ndarray:
    codes = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    return cv2.rotate(image, codes[degrees]) if degrees in codes else image


def split_spread(image: np.ndarray, min_aspect: float = 1.15) -> list[np.ndarray]:
    """Split a two-page spread into left and right pages at the gutter.

    Only landscape crops are spreads. The cut follows the gutter's path, not
    one column, since text blocks can lean; each page keeps its side with
    paper painted over the other.
    """
    h, w = image.shape[:2]
    if h == 0 or w / float(h) < min_aspect:
        return [image]

    path = _gutter_path(image)
    if path.max() - path.min() < GUTTER_PATH_MIN_LEAN * w:
        x = int(round(float(path.mean())))
        return [image[:, :x], image[:, x:]]
    paper = np.median(image.reshape(-1, image.shape[-1]), axis=0) if image.ndim == 3 \
        else np.median(image)
    xs = np.arange(w)[None, :]
    left_of = xs < path[:, None]
    left = image.copy()
    left[~left_of] = paper
    right = image.copy()
    right[left_of] = paper
    x_hi = int(np.ceil(path.max())) + 1
    x_lo = int(np.floor(path.min()))
    return [left[:, :x_hi], right[:, x_lo:]]


# A gutter path whose ends differ by less than this fraction of the width
# is straight, cut as one column.
GUTTER_PATH_MIN_LEAN = 0.003


_SEAM_UNAVAILABLE_SAID = False     # the one-line note, once a run


# The seam may wander this far from the whole-sheet gutter column.
GUTTER_SEAM_REACH = 0.10


# Seam costs. A letter must outweigh any detour the grid allows: a full
# traverse through shadow costs under 2000 * 0.001.
GUTTER_SEAM_COST_LETTER = 1e4


GUTTER_SEAM_COST_PLATE = 1e2


GUTTER_SEAM_COST_SHADOW = 1e-3


# Cells within this fraction of the width of any content cost up to this
# much more, so the seam keeps its distance where it can.
GUTTER_SEAM_MARGIN = 0.01


GUTTER_SEAM_COST_NEAR = 1e-2


# An ink component at least this tall (fraction of the sheet) is a line,
# not a letter: a crease, a rule, the edge of the spine's shadow.
GUTTER_SEAM_LINE_HEIGHT = 0.30


# A dark band taller than this fraction of the sheet is the spine's shadow,
# which the seam may run through; anything shorter is content.
GUTTER_SEAM_MAX_CONTENT_HEIGHT = 0.70


def _gutter_path(image: np.ndarray) -> np.ndarray:
    """The gutter's x for every row: the minimum-cost seam through the gap
    between the pages. Content costs, the spine's shadow is free, and a slight
    pull keeps the seam near the whole-sheet column. A seam that barely
    leans returns that column.
    """
    h, w = image.shape[:2]
    whole = float(_gutter_x(image))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # A 2000-pixel grid: coarser, the gaps between lines close up and the
    # seam cannot slip between them.
    probe_w = min(w, 2000)
    scale = probe_w / float(w)
    sh = max(8, int(h * scale))
    small = cv2.resize(gray, (probe_w, sh))
    # Ink is found at near full resolution and max-pooled onto the grid:
    # coarser, strokes become blobs that merge with the shadow, and the
    # 9-pixel kernel joins adjacent lines.
    fine_w = min(w, 6000)
    fine = gray if fine_w == w else cv2.resize(gray, (fine_w, max(8, int(h * fine_w / w))))
    fhat = cv2.morphologyEx(fine, cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    ink = cv2.resize((fhat > 40).astype(np.float32), (probe_w, sh),
                     interpolation=cv2.INTER_AREA) > 0
    # Tall thin ink is a crease or rule, not letters; the dark and shadow
    # rules below decide it.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    tall = [i for i in range(1, n) if stats[i, cv2.CC_STAT_HEIGHT] >= GUTTER_SEAM_LINE_HEIGHT * sh]
    if tall:
        ink &= ~np.isin(labels, tall)
    core = small[int(sh * 0.2):max(int(sh * 0.2) + 1, int(sh * 0.8)),
                 int(probe_w * 0.2):int(probe_w * 0.8)]
    paper = float(np.percentile(core, 75))
    dark = small < paper * PAGE_LEVEL_RATIO
    # Graded costs, shadow < plate < letter, far enough apart that no detour
    # the grid allows costs more than one letter.
    shadow_cols = dark.mean(axis=0) >= GUTTER_SEAM_MAX_CONTENT_HEIGHT
    cost_map = np.zeros((sh, probe_w), dtype=np.float32)
    cost_map[dark] = GUTTER_SEAM_COST_PLATE
    cost_map[:, shadow_cols] = np.where(dark[:, shadow_cols], GUTTER_SEAM_COST_SHADOW, 0.0)
    cost_map[ink] = GUTTER_SEAM_COST_LETTER
    # Cells near content cost a little more, so the seam keeps to the middle
    # of the gap rather than tracing a plate's edge.
    away = cv2.distanceTransform((~(ink | dark)).astype(np.uint8), cv2.DIST_L2, 3)
    margin = max(2.0, GUTTER_SEAM_MARGIN * probe_w)
    cost_map += GUTTER_SEAM_COST_NEAR * np.clip(1.0 - away / margin, 0.0, 1.0).astype(np.float32)
    wx = whole * scale
    lo = max(0, int(wx - GUTTER_SEAM_REACH * probe_w))
    hi = min(probe_w, int(wx + GUTTER_SEAM_REACH * probe_w) + 1)
    if hi - lo < 8:
        return np.full(h, whole, dtype=np.float32)
    xs = np.arange(lo, hi)
    cost = cost_map[:, lo:hi] \
        + (np.abs(xs - wx) / probe_w).astype(np.float32)[None, :] * 1e-4
    # scikit-image comes with the `geometry` extra; without it the spread is
    # cut straight down the gutter, and said. Free rows above and below let
    # the seam start and end in any column.
    try:
        from skimage.graph import route_through_array
    except ImportError:
        if not _SEAM_UNAVAILABLE_SAID:
            globals()["_SEAM_UNAVAILABLE_SAID"] = True
            print("  [~] scikit-image is not installed, so a spread is cut "
                  "straight down its gutter and not along the fold's own "
                  "line (pip install 'codicology[geometry]')")
        return np.full(h, whole, dtype=np.float32)
    free = np.full((1, hi - lo), 1e-6, dtype=np.float32)
    grid = np.vstack([free, cost + 1e-6, free])
    start_col = int(np.clip(round(wx) - lo, 0, hi - lo - 1))
    route, _total = route_through_array(grid, (0, start_col), (sh + 1, start_col),
                                        fully_connected=True, geometric=False)
    seam = np.full(sh, float(start_col), dtype=np.float32)
    for r, cidx in route:
        if 1 <= r <= sh:
            seam[r - 1] = cidx
    seam = (seam + lo + 0.5) / scale
    path = np.interp(np.arange(h), (np.arange(sh) + 0.5) / scale, seam,
                     left=seam[0], right=seam[-1])
    if path.max() - path.min() < GUTTER_PATH_MIN_LEAN * w:
        return np.full(h, whole, dtype=np.float32)
    return np.clip(path, 0, w - 1).astype(np.float32)


def _gutter_x(image: np.ndarray) -> int:
    """The column where the spine divides a spread crop.

    The darkest smoothed vertical band near the middle, with the fallbacks
    split_spread has always used: trim to the lit page first, and take the
    middle when no pronounced shadow exists.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    kernel = max(3, (w // 100) | 1)

    # Keep each column's brightest strip: a spine is dark at every height,
    # a photograph only where it sits.
    y0, y1 = int(h * 0.15), int(h * 0.85)
    if y1 <= y0:  # a crop too short for the margin trim to leave any rows
        y0, y1 = 0, h
    edges = np.linspace(y0, y1, GUTTER_STRIPS + 1).astype(int)
    strips = [cv2.blur(gray[a:b].mean(axis=0).reshape(1, -1).astype(np.float32), (kernel, 1)).ravel()
              for a, b in zip(edges[:-1], edges[1:]) if b > a]
    if not strips:  # still nothing — fewer rows than GUTTER_STRIPS to divide
        strips = [gray[y0:y1].mean(axis=0).astype(np.float32)]
    smooth = np.maximum.reduce(strips) if len(strips) > 1 else strips[0]

    # detect_page can overshoot onto the dark surface, darker than any
    # gutter; trim back to the lit page first.
    page_level = float(np.percentile(smooth, 75))
    bright = np.flatnonzero(smooth > page_level * PAGE_LEVEL_RATIO)
    left, right = (int(bright[0]), int(bright[-1]) + 1) if bright.size else (0, w)
    if right - left < w * 0.5:  # nothing page-like found; trust the whole crop
        left, right = 0, w
    inner = right - left

    lo, hi = left + int(inner * 0.35), left + int(inner * 0.65)
    # Hunt among ink-free columns first: a faint spine shadow can be lighter
    # than a text column's ink, and the fold holds no strokes.
    probe_w = 1000
    small_g = cv2.resize(gray, (probe_w, max(8, int(h * probe_w / w))))
    hat = cv2.morphologyEx(small_g, cv2.MORPH_BLACKHAT,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    ink_cols = np.interp(np.arange(w), np.linspace(0, w - 1, probe_w),
                         (hat > 40).mean(axis=0))
    window = np.arange(lo, hi)
    inkfree = window[ink_cols[lo:hi] < 0.002]
    if inkfree.size:
        x = int(inkfree[np.argmin(smooth[inkfree])])
    else:
        # No ink-free column: the least-ink column is the fold; the
        # darkest is text.
        x = int(window[np.argmin(ink_cols[lo:hi])])

    # No pronounced shadow: the crop caught only part of the spread. Halving
    # is wrong by a predictable margin; argmin could cut a text column.
    if float(np.median(smooth[left:right])) - float(smooth[x]) < GUTTER_MIN_DEPTH:
        x = left + inner // 2
    return x


def _warp_transform(corners: np.ndarray):
    """The perspective matrix and output size warp_page would use."""
    tl, tr, br, bl = corners
    out_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    out_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(corners, dst), out_w, out_h


def warp_page(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Perspective-correct the detected page to a flat rectangle."""
    M, out_w, out_h = _warp_transform(corners)
    return cv2.warpPerspective(image, M, (out_w, out_h))


# ── Page deduplication ────────────────────────────────────────────────────────

def _thumb(image: np.ndarray, size: int = 64) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(gray, (size, size)).astype(np.float32)


def scan_motion(video_path: str, stride: int = 1) -> list[float]:
    """Per-frame motion for the whole video. Thumbnails only, so this is cheap."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    motions: list[float] = []
    prev: np.ndarray | None = None
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if stride > 1 and idx % stride:
            idx += 1
            continue
        idx += 1
        thumb = _thumb(frame)
        motions.append(0.0 if prev is None else float(np.abs(thumb - prev).mean()))
        prev = thumb

    cap.release()
    return motions


def _otsu_split(values: list[float], empty: float) -> float:
    """The valley between two clusters in a 1D distribution: Otsu evaluated
    exactly on the sorted samples (a 256-bin histogram can put the cut inside
    the lower cluster). Returns the midpoint of the dividing gap.
    """
    arr = np.sort(np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64))
    n = arr.size
    if n < 2 or arr[-1] - arr[0] < 1e-9:
        return empty

    total = float(arr.sum())
    csum = np.cumsum(arr)[:-1]
    k = np.arange(1, n, dtype=np.float64)
    w0 = k / n
    mu0 = csum / k
    mu1 = (total - csum) / (n - k)
    variance = w0 * (1.0 - w0) * (mu0 - mu1) ** 2

    best = float(variance.max())
    ties = np.flatnonzero(variance >= best - 1e-12)
    widest = ties[int(np.argmax(arr[ties + 1] - arr[ties]))]
    return float(arr[widest] + arr[widest + 1]) / 2.0


def auto_motion_threshold(motions: list[float]) -> float:
    """Split still frames from page turns by Otsu on the motion values, which
    are bimodal: holds and turns."""
    return _otsu_split(motions, float("inf"))


MIN_CLUSTER_RATIO = 3.0


def _cluster_cut(values: list[float], min_ratio: float = MIN_CLUSTER_RATIO) -> float:
    """Cut between a low and a high cluster of positive values, or -inf if they
    do not divide into two.

    Split in log space, since the values span orders of magnitude. The sides
    must differ by min_ratio, so a single cluster is not split.
    """
    positive = [float(v) for v in values if np.isfinite(v) and v > 0]
    if len(positive) < 2:
        return float("-inf")
    cut = _otsu_split([float(np.log10(v)) for v in positive], float("-inf"))
    if not np.isfinite(cut):
        return float("-inf")

    arr = np.asarray(positive)
    cut = float(10.0 ** cut)
    lower, upper = arr[arr < cut], arr[arr >= cut]
    if lower.size == 0 or upper.size == 0 or upper.min() < min_ratio * lower.max():
        return float("-inf")
    return cut


def auto_blur_threshold(scores: list[float]) -> float:
    """Sharpness below which a frame is a motion-smeared fragment of a turn."""
    return _cluster_cut(scores)


def auto_hold_threshold(run_lengths: list[int]) -> float:
    """Still-frame count below which a stretch is a pause mid-turn, not a page."""
    return _cluster_cut([float(r) for r in run_lengths])


def select_page_frames(
    video_path: str,
    output_dir: str,
    motion_threshold: float,
    min_still_frames: int,
    stride: int = 1,
    min_area_ratio: float = 0.15,
) -> tuple[list[str], list[float], list[float], list[int]]:
    """Stream the video and save the best frame for each physical page.

    Segments on motion, not content: consecutive prose pages look alike
    downsampled. Motion is measured on every frame, since a fast turn can
    fall between subsampled ones.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    saved: list[str] = []
    sharpness: list[float] = []
    held_frames: list[int] = []
    motions: list[float] = []
    prev_thumb: np.ndarray | None = None
    # The best-scoring frames this run, worst-first, capped at CANDIDATE_POOL,
    # so the later detectability check has fallbacks.
    candidates: list[tuple[float, float, np.ndarray]] = []  # (score, sharp, frame)
    # The same, excluding the run's first SETTLE_MARGIN frames: a hand still
    # withdrawing at a corner escapes the hand penalty.
    settled: list[tuple[float, float, np.ndarray]] = []
    # Best-scoring frames among those that held still: stillness gates, the
    # score ranks. Stillness alone picks a hand resting flat on the page.
    steady: list[tuple[float, float, np.ndarray]] = []
    # The run's least-moving frames, worst-first, used only when none cleared
    # QUIET_GATE: (unsteadiness, score, sharp, frame).
    quiet: list[tuple[float, float, float, np.ndarray]] = []
    # Unsteadiness is the larger of the motion into and out of a frame; the
    # motion out is known only after the next read, so each frame waits here.
    pending: tuple[float, float, float, np.ndarray] | None = None
    run_len = 0

    def admit_pending(next_motion: float) -> None:
        """Rank the held-back frame now that the motion after it is known."""
        nonlocal pending, steady, quiet
        if pending is None:
            return
        p_motion, p_score, p_sharp, p_frame = pending
        pending = None
        unsteady = max(p_motion, next_motion)
        if unsteady < QUIET_GATE:
            if len(steady) < CANDIDATE_POOL or p_score > steady[0][0]:
                steady.append((p_score, p_sharp, p_frame))
                steady.sort(key=lambda c: c[0])   # worst first, like the others
                if len(steady) > CANDIDATE_POOL:
                    steady.pop(0)
        if len(quiet) < QUIET_POOL or unsteady < quiet[0][0]:
            quiet.append((unsteady, p_score, p_sharp, p_frame))
            quiet.sort(key=lambda c: -c[0])      # worst first, like the others
            if len(quiet) > QUIET_POOL:
                quiet.pop(0)

    def flush_run() -> None:
        nonlocal candidates, settled, steady, quiet, pending, run_len
        if run_len >= min_still_frames and (steady or quiet or settled or candidates):
            # Steady frames first; then the stillest, for a hold that never
            # settled; then the score pools, for a run too short to settle.
            if steady:
                best_frame, best_sharp = _pick_detectable(steady, min_area_ratio)
            elif quiet:
                best_frame, best_sharp = _pick_quietest(quiet, min_area_ratio)
            else:
                pool = settled if settled else candidates
                best_frame, best_sharp = _pick_detectable(pool, min_area_ratio)
            path = os.path.join(output_dir, f"raw_{len(saved):04d}.png")
            cv2.imwrite(path, best_frame)
            saved.append(path)
            sharpness.append(best_sharp)   # report focus, not the hand-adjusted rank
            held_frames.append(run_len)
        candidates, settled, steady, quiet, pending, run_len = [], [], [], [], None, 0

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if stride > 1 and idx % stride:
            idx += 1
            continue
        idx += 1

        thumb = _thumb(frame)
        motion = 0.0 if prev_thumb is None else float(np.abs(thumb - prev_thumb).mean())
        prev_thumb = thumb
        motions.append(motion)

        # Resolve the previous frame first, so a run's last frame is rated
        # against the lift that ended the run.
        admit_pending(motion)

        if motion < motion_threshold:
            run_len += 1
            score, sharp = _frame_score(frame)
            wants_candidates = len(candidates) < CANDIDATE_POOL or score > candidates[0][0]
            wants_settled = (run_len > SETTLE_MARGIN
                            and (len(settled) < CANDIDATE_POOL or score > settled[0][0]))
            # A frame already moving more than the gate or the worst held
            # can never make a pool, so need not be copied.
            wants_quiet = (run_len > SETTLE_MARGIN
                           and (motion < QUIET_GATE
                                or len(quiet) < QUIET_POOL
                                or motion < quiet[0][0]))
            if wants_candidates or wants_settled or wants_quiet:
                frame_copy = frame.copy()
                if wants_candidates:
                    candidates.append((score, sharp, frame_copy))
                    candidates.sort(key=lambda c: c[0])
                    if len(candidates) > CANDIDATE_POOL:
                        candidates.pop(0)
                if wants_settled:
                    settled.append((score, sharp, frame_copy))
                    settled.sort(key=lambda c: c[0])
                    if len(settled) > CANDIDATE_POOL:
                        settled.pop(0)
                if wants_quiet:
                    pending = (motion, score, sharp, frame_copy)
        else:
            flush_run()

    # The video ended rather than the page moving, so there is no motion after
    # the held frame to hold against it; its own reading is all there is.
    if pending is not None:
        admit_pending(pending[0])
    flush_run()
    cap.release()
    return saved, motions, sharpness, held_frames


def _pick_quietest(
    quiet: list[tuple[float, float, float, np.ndarray]],
    min_area_ratio: float,
) -> tuple[np.ndarray, float]:
    """Among a run's least-moving frames, take the stillest usable one.

    Ranked by stillness, not sharpness: ghosting doubles edges, which a
    Laplacian counts as detail. The score only steps over frames with a hand
    on the text or no detectable page.
    """
    ordered = sorted(quiet, key=lambda c: c[0])
    for _unsteady, score, sharp, frame in ordered:
        if score > 0 and detect_page(frame, min_area_ratio) is not None:
            return frame, sharp
    # Every still frame has a hand on it: keep the stillest one a page can still
    # be cropped out of rather than reaching back to a moving frame.
    for _unsteady, _score, sharp, frame in ordered:
        if detect_page(frame, min_area_ratio) is not None:
            return frame, sharp
    return ordered[0][3], ordered[0][2]


def _pick_detectable(
    candidates: list[tuple[float, float, np.ndarray]],
    min_area_ratio: float,
) -> tuple[np.ndarray, float]:
    """Among a run's best-scoring frames, prefer one where a page is found,
    probed at the same min_area_ratio the main pass uses."""
    for score, sharp, frame in sorted(candidates, key=lambda c: -c[0]):
        if detect_page(frame, min_area_ratio) is not None:
            return frame, sharp
    best = max(candidates, key=lambda c: c[0])
    return best[2], best[1]


# ── Image enhancement ─────────────────────────────────────────────────────────

def text_angle(image: np.ndarray) -> float:
    """Angle of the page's text lines in degrees, or 0.0 when there is no
    text: the rotation whose row-ink profile varies most."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if min(h, w) < 40:
        return 0.0
    scale = DESKEW_WIDTH / float(w)
    small = cv2.resize(gray, (DESKEW_WIDTH, max(8, int(h * scale))))
    sh, sw = small.shape[:2]
    core = small[int(sh * 0.1) : int(sh * 0.9), int(sw * 0.1) : int(sw * 0.9)]

    # Black-hat keeps only dark strokes narrower than the kernel; plain
    # darkness would level the page against the desk's edge.
    stroke = cv2.getStructuringElement(cv2.MORPH_RECT, (DESKEW_STROKE, DESKEW_STROKE))
    strokes = cv2.morphologyEx(core, cv2.MORPH_BLACKHAT, stroke)
    if strokes.max() < 12:
        return 0.0
    ink = (strokes > max(12.0, float(np.percentile(strokes, 99)) * 0.35)).astype(np.float32)
    if ink.mean() < DESKEW_MIN_INK:
        return 0.0  # a blank or near-blank page has no baseline to read

    centre = (core.shape[1] / 2.0, core.shape[0] / 2.0)
    angles = np.arange(-DESKEW_MAX_DEG, DESKEW_MAX_DEG + 1e-9, DESKEW_STEP_DEG)
    variances = []
    for angle in angles:
        M = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        rotated = cv2.warpAffine(ink, M, (core.shape[1], core.shape[0]))
        variances.append(float(rotated.sum(axis=1).var()))

    # Text gives a sharp peak; textures (cloth, wood grain) a flat response
    # that must not turn the page.
    peak = float(np.max(variances))
    typical = float(np.median(variances))
    if typical <= 0 or peak / typical < DESKEW_PEAK_RATIO:
        return 0.0
    return float(angles[int(np.argmax(variances))])


def deskew_page(image: np.ndarray) -> np.ndarray:
    """Rotate the page so its text sits level: catches leans no test on the
    outline can see, and being rigid never stretches the page."""
    angle = text_angle(image)
    if abs(angle) < DESKEW_MIN_DEG:
        return image

    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    out_w, out_h = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += out_w / 2.0 - w / 2.0
    M[1, 2] += out_h / 2.0 - h / 2.0
    # Fill the uncovered wedges with white: repeating edge pixels smears the
    # border into the corners.
    return cv2.warpAffine(image, M, (out_w, out_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))


def enhance_page(image: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    pil = ImageEnhance.Contrast(pil).enhance(1.3)
    pil = ImageEnhance.Sharpness(pil).enhance(1.5)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# Under this many words on the photograph (a plate, a blank, a cover), the
# witness has nothing to compare and the rectified sheet is taken.
WITNESS_MIN_WORDS = 20


def capture_pages(image: np.ndarray, *, rectify: bool = True, enhance: bool = True,
                  deskew: bool = True, split_spreads: bool = True,
                  workdir: "str | None" = None, min_area_ratio: float = 0.15,
                  ) -> "tuple[list[np.ndarray], dict]":
    """One photograph (already rotated) → its pages, flat and upright.

    The rectifier flattens the sheet; a landscape sheet is split at the
    gutter; each page is trimmed to paper, enhanced and levelled. The witness
    is the one gate: a sheet that lost most of the photograph's words is
    refused and the photograph kept. The returned dict reports rectified,
    split, and why the photograph was kept if it was.
    """
    info = {"rectified": False, "split": False, "kept_photo": None}
    sheet = image
    if rectify:
        cand, ok = _rectify.rectify(image)
        if not ok:
            info["kept_photo"] = "no rectifier"
        else:
            sheet = cand
            info["rectified"] = True
            if workdir and shutil.which("tesseract"):
                # No testimony (a timed-out or failed read) is not a
                # verdict: the sheet stands unless both readings exist.
                w_before = _rectify.witness(image, workdir)
                w_after = _rectify.witness(sheet, workdir) if w_before else None
                if w_before and w_after:
                    before, after = w_before[0], w_after[0]
                    if before >= WITNESS_MIN_WORDS and after < _rectify.WITNESS_KEEP_RATIO * before:
                        info.update(rectified=False, kept_photo=(before, after))
                        sheet = image
    # Split only a photograph showing a page over a good share of the frame:
    # bare desk or a cover's title label would split as a landscape "sheet".
    seen = False
    if split_spreads:
        outline = detect_page(image, min_area_ratio)
        seen = outline is not None and cv2.contourArea(
            outline.astype(np.float32)) >= 0.30 * image.shape[0] * image.shape[1]
        if seen and not info["rectified"]:
            # A photograph kept as shot is the whole frame; whether it holds
            # a spread is the outline's shape (a closed cover is portrait).
            _x, _y, ow, oh = cv2.boundingRect(outline.astype(np.float32))
            seen = oh > 0 and ow / float(oh) >= 1.15
    parts = split_spread(sheet) if seen else [sheet]
    info["split"] = len(parts) > 1
    out = []
    info["squared"] = 0
    for part in parts:
        if info["rectified"]:
            # Trim twice: before deskew, while the sheet's edges are the
            # image's; after squaring, when the spine's shadow is vertical.
            # Deskew's white corner wedges would stop a single later trim.
            part = _rectify.paper_crop(part)
        if enhance:
            part = enhance_page(part)
        if deskew:
            # Deskew stays for rectified pages: squaring cannot measure
            # front matter, plates or insets, and nothing else levels them.
            part = deskew_page(part)
        if info["rectified"]:
            # Squaring takes the rectifier's residual trapezoid or lean, and
            # levels the surround for the second trim.
            before = part
            part, _conv = _rectify.square(part)
            info["squared"] += part is not before
            part = _rectify.paper_crop(part)
        out.append(part)
    return out, info
