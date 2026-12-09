"""Page geometry from a photograph: one learned rectifier (UVDoc, via
transformers), then the split. The model maps a grid over the flattened sheet
to photograph positions; around it, sizing, a trim back to paper, and a
witness that reports a failed rectification instead of shipping it.
"""
from __future__ import annotations

import os
import subprocess

import cv2
import numpy as np

MODEL_ID = "PaddlePaddle/UVDoc_safetensors"

# Edge columns and rows darker than this fraction of paper brightness are
# surround (desk, cover, spine shadow). Shared with the gutter hunt.
PAPER_LEVEL_RATIO = 0.6
# Higher along columns: a spine shadow can sit just under 0.6 of paper.
PAPER_LEVEL_RATIO_COLS = 0.7
# A column or row is judged by this percentile of its pixels, so it must be
# dark along nine tenths of its length to count as surround.
PAPER_PROFILE_PCT = 90
# Maximum trim per side; more means a dark plate or page, which is content.
PAPER_MAX_TRIM = 0.12
# A bright gap this narrow (fraction of the side) before a dark run is the
# facing page's sliver, not the page's margin.
PAPER_SLIVER = 0.03
# A wider gap dimmer than this fraction of paper is still surround (penumbra).
PAPER_DIM_RATIO = 0.85
# A rectified sheet reading fewer than this fraction of the photograph's
# words has lost text; the photograph is kept and reported.
WITNESS_KEEP_RATIO = 0.6

_state: dict = {"tried": False, "model": None, "proc": None, "device": None,
                "error": None}


def _load() -> bool:
    if _state["tried"]:
        return _state["model"] is not None
    _state["tried"] = True
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        model = AutoModel.from_pretrained(MODEL_ID)
        proc = AutoImageProcessor.from_pretrained(MODEL_ID)
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        model.to(device).eval()
        _state.update(model=model, proc=proc, device=device)
        return True
    except Exception as exc:  # missing extra, no network for the first fetch, ...
        _state["error"] = f"{type(exc).__name__}: {exc}"
        return False


def available() -> bool:
    """Whether the rectifier can run here (the extra installed, weights on hand)."""
    return _load()


def unavailable_reason() -> str:
    _load()
    return _state["error"] or "not tried"


def grid_for(image: np.ndarray) -> "np.ndarray | None":
    """The rectifier's map for one photograph: (rows, cols, 2) positions in
    the photograph, in pixels, for a regular grid over the flattened sheet.
    None when the model is not available."""
    if not _load():
        return None
    import torch
    from PIL import Image
    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    inputs = _state["proc"](images=rgb, return_tensors="pt")
    inputs.pop("original_images", None)
    with torch.no_grad():
        out = _state["model"](**{k: v.to(_state["device"]) for k, v in inputs.items()})
    g = out.last_hidden_state[0].float().cpu().numpy()  # 2 x rows x cols, in -1..1
    h, w = image.shape[:2]
    return np.stack([(g[0] + 1.0) / 2.0 * (w - 1), (g[1] + 1.0) / 2.0 * (h - 1)],
                    axis=-1).astype(np.float32)


def sheet_size(grid: np.ndarray) -> tuple[int, int]:
    """(width, height) the flattened sheet is rendered at: the grid's own
    mean row and column lengths in the photograph, so proportions and type
    size are kept. Rendering at the photograph's size distorts the aspect.
    """
    rows = np.linalg.norm(np.diff(grid, axis=1), axis=-1).sum(axis=1).mean()
    cols = np.linalg.norm(np.diff(grid, axis=0), axis=-1).sum(axis=0).mean()
    # A span of W-1 pixel steps is W pixels wide.
    return max(8, int(round(float(rows))) + 1), max(8, int(round(float(cols))) + 1)


def sample(image: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The photograph resampled along the grid: the flattened sheet.

    Upsampled with align_corners, as the model's renderer does; otherwise
    the sheet is rescaled by (cols-1)/cols.
    """
    import torch
    import torch.nn.functional as F
    out_w, out_h = sheet_size(grid)
    t = torch.from_numpy(np.ascontiguousarray(grid.transpose(2, 0, 1))).unsqueeze(0)
    dense = F.interpolate(t, size=(out_h, out_w), mode="bilinear",
                          align_corners=True)[0].numpy()
    mx, my = np.ascontiguousarray(dense[0]), np.ascontiguousarray(dense[1])
    return cv2.remap(image, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def rectify(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """The photograph as a flat sheet, or the photograph itself when the
    rectifier is not available. The flag says which."""
    if image.ndim != 3:
        return image, False
    grid = grid_for(image)
    if grid is None:
        return image, False
    return sample(image, grid), True


def paper_crop(page: np.ndarray) -> np.ndarray:
    """Trim dark surround from the sheet's edges, back to the paper, never
    past PAPER_MAX_TRIM of a side."""
    h, w = page.shape[:2]
    if h < 16 or w < 16:
        return page
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page
    pw = 400
    small = cv2.resize(gray, (pw, max(8, int(h * pw / w))))
    sh, sw = small.shape
    core = small[int(sh * 0.2):max(int(sh * 0.2) + 1, int(sh * 0.8)),
                 int(sw * 0.2):max(int(sw * 0.2) + 1, int(sw * 0.8))]
    paper = float(np.percentile(core, 75))
    dim = paper * PAPER_DIM_RATIO
    # A percentile, not the median: surround is dark along the whole column,
    # a large plate only along part of it.
    cols = np.percentile(small, PAPER_PROFILE_PCT, axis=0)
    rows = np.percentile(small, PAPER_PROFILE_PCT, axis=1)

    def walk(p, chain):
        level = paper * (PAPER_LEVEL_RATIO_COLS if chain else PAPER_LEVEL_RATIO)
        """How far in from one edge the surround reaches: dark runs, and —
        along columns only — dark runs behind a gap that is not paper.
        The split leaves the facing page's edge between the cut and the
        spine's shadow: a sliver at most a few percent wide, or a wider
        penumbra that is dim (measured 145-173 grey against paper at
        220). A walk that stopped there left the shadow's line on 27 of
        130 pages. A gap at paper brightness is the page's own margin,
        so a rule behind a real margin is never reached; rows never chain
        at all."""
        lim = len(p)
        sliver = max(2, int(lim * PAPER_SLIVER / PAPER_MAX_TRIM))
        i = 0
        while i < lim:
            k = i
            while k < lim and p[k] >= level:
                k += 1
            if k >= lim or (k > i and not chain):
                break
            # The gap's mean, not its brightest column: a penumbra fades.
            gap_is_surround = (k - i <= sliver) or float(np.mean(p[i:k])) < dim
            if k > i and not gap_is_surround:
                break
            j = k
            while j < lim and p[j] < level:
                j += 1
            i = j
        return i

    def trim(prof, n, chain):
        lim = int(n * PAPER_MAX_TRIM)
        a = walk(prof[:lim], chain)
        b = n - walk(prof[n - lim:][::-1], chain)
        return a, b

    x0, x1 = trim(cols, sw, chain=True)
    y0, y1 = trim(rows, sh, chain=False)
    X0, X1 = int(x0 * w / sw), int(np.ceil(x1 * w / sw))
    Y0, Y1 = int(y0 * h / sh), int(np.ceil(y1 * h / sh))
    if X1 - X0 < w * 0.5 or Y1 - Y0 < h * 0.5:
        return page
    return page[Y0:Y1, X0:X1]


# Convergence below the minimum is fit noise; above the cap it is a misread
# (a figure taken for lines), not perspective.
SQUARE_MIN_DEG = 0.4
SQUARE_MAX_DEG = 4.0
SQUARE_MIN_LINES = 10


def text_edges(page: np.ndarray, probe_w: int = 1200):
    """The text block's left and right edges as lines x = a*y + b, in page
    pixels, fitted to the full-measure lines near the dominant extents.

    Returns (left, right, n_lines), or None under SQUARE_MIN_LINES lines.
    """
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page
    h, w = gray.shape
    s = probe_w / float(w)
    g = cv2.resize(gray, (probe_w, max(8, int(h * s))))
    ph, pw = g.shape
    hat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    ink = (hat > max(12, np.percentile(hat, 99) * 0.35)).astype(np.uint8)
    m = int(0.02 * ph), int(0.02 * pw)
    ink[:m[0]] = 0; ink[-m[0]:] = 0; ink[:, :m[1]] = 0; ink[:, -m[1]:] = 0
    merged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))
    rows = merged.mean(axis=1) > 0.03
    L, R, Y = [], [], []
    y = 0
    while y < ph:
        if rows[y]:
            j = y
            while j < ph and rows[j]:
                j += 1
            if 4 <= j - y <= 0.05 * ph:
                cols = np.where(merged[y:j].max(axis=0) > 0)[0]
                if len(cols) and cols[-1] - cols[0] > 0.45 * pw:
                    L.append(cols[0]); R.append(cols[-1]); Y.append((y + j) / 2.0)
            y = j
        else:
            y += 1
    if len(L) < SQUARE_MIN_LINES:
        return None
    L, R, Y = np.array(L, float), np.array(R, float), np.array(Y, float)
    keepL = np.abs(L - np.median(L)) < 0.03 * pw
    keepR = np.abs(R - np.median(R)) < 0.03 * pw

    def fit(x, yy):
        if len(x) < SQUARE_MIN_LINES:
            return None
        for _ in range(2):
            a, b = np.polyfit(yy, x, 1)
            res = x - (a * yy + b)
            keep = np.abs(res) < 3 * (np.median(np.abs(res)) + 1e-6) + 2
            if keep.sum() < SQUARE_MIN_LINES:
                return None
            x, yy = x[keep], yy[keep]
        a, b = np.polyfit(yy, x, 1)
        return float(a), float(b / s)  # slope is scale-free; intercept back to page pixels

    left, right = fit(L[keepL], Y[keepL]), fit(R[keepR], Y[keepR])
    if left is None or right is None:
        return None
    return left, right, int(min(keepL.sum(), keepR.sum()))


def square(page: np.ndarray) -> tuple[np.ndarray, float]:
    """The page with its text block's edges made parallel and vertical,
    removing the small trapezoid the rectifier leaves at the spine.

    Returns the page and the convergence in degrees (0.0 when unmeasurable).
    """
    found = text_edges(page)
    if found is None:
        return page, 0.0
    (aL, bL), (aR, bR), _n = found
    conv = float(np.degrees(np.arctan(aR) - np.arctan(aL)))
    lean = float(np.degrees((np.arctan(aR) + np.arctan(aL)) / 2.0))
    # Convergence or lean: parallel but tilted edges still need levelling.
    needed = max(abs(conv), abs(lean))
    if needed < SQUARE_MIN_DEG or abs(conv) > SQUARE_MAX_DEG or abs(lean) > SQUARE_MAX_DEG:
        return page, conv
    h, w = page.shape[:2]
    yt, yb = 0.15 * h, 0.85 * h
    xl = lambda y: aL * y + bL
    xr = lambda y: aR * y + bR
    src = np.float32([[xl(yt), yt], [xr(yt), yt], [xr(yb), yb], [xl(yb), yb]])
    x0 = (xl(yt) + xl(yb)) / 2.0
    wm = ((xr(yt) - xl(yt)) + (xr(yb) - xl(yb))) / 2.0
    dst = np.float32([[x0, yt], [x0 + wm, yt], [x0 + wm, yb], [x0, yb]])
    H = cv2.getPerspectiveTransform(src, dst)
    # The canvas holds the whole warped page, or widening the narrow end
    # would push margin content off the edge.
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x_min, y_min = np.floor(moved.min(axis=0)); x_max, y_max = np.ceil(moved.max(axis=0))
    shift = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    out_w, out_h = int(x_max - x_min) + 1, int(y_max - y_min) + 1
    paper = tuple(float(v) for v in np.median(page.reshape(-1, page.shape[-1]) if page.ndim == 3 else page.reshape(-1, 1), axis=0))
    out = cv2.warpPerspective(page, shift @ H, (out_w, out_h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
    return out, conv


def witness(image: np.ndarray, workdir: str,
            scale: float = 0.6) -> "tuple[int, float, float] | None":
    """(words, mean confidence, coverage) from tesseract, or None when it
    gave no testimony at all. Coverage is the fraction of ten horizontal
    bands holding a word.

    None, not zero, on failure or timeout: a "0 words" from a timeout must
    not count as a verdict against a sheet.
    """
    p = os.path.join(workdir, "_witness.png")
    h, w = image.shape[:2]
    cv2.imwrite(p, cv2.resize(image, (max(8, int(w * scale)), max(8, int(h * scale)))))
    try:
        r = subprocess.run(["tesseract", p, "stdout", "--psm", "3", "tsv"],
                           capture_output=True, timeout=600)
    except Exception:
        return None
    finally:
        try:
            os.remove(p)
        except OSError:
            pass
    confs, centers = [], []
    for line in r.stdout.decode("utf-8", "replace").splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 12 and f[0] == "5" and f[11].strip():
            try:
                c = float(f[10])
                top, height = float(f[7]), float(f[9])
            except ValueError:
                continue
            if c >= 0:
                confs.append(c)
                centers.append(top + height / 2.0)
    if confs:
        bands = {min(9, int(10.0 * y / max(1.0, h * scale))) for y in centers}
        coverage = len(bands) / 10.0
    else:
        coverage = 0.0
    return len(confs), (float(np.mean(confs)) if confs else 0.0), coverage
