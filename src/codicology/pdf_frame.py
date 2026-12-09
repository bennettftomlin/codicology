"""One frame for a PDF page (its crop box, in the PDF's user space) and box
conversions between page fractions and PDF points. Every PDF region query
goes through these, as does how a placed image is turned or flipped.
"""
from __future__ import annotations

from PIL import Image


# Page fractions are of the crop box; PDF coordinates are of user space,
# whose origin is the media box corner. They differ where the crop box is
# inset, so every conversion must go through the frame, not the page size.
# A /Rotate is not handled.

def _page_frame(page) -> "tuple[float, float, float, float]":
    """(x, y, width, height) of what the page draws, in its user space."""
    pw, ph = page.get_size()
    try:
        x0, y0, _, _ = page.get_bbox()
    except Exception:
        x0 = y0 = 0.0
    return float(x0), float(y0), float(pw), float(ph)


def _pdf_box_to_normalized(b, frame):
    """A PDF-space rect (bottom-up y) as a normalized box (top-down y). The
    y-flip lives here and in _normalized_to_pdf and nowhere else."""
    x0, y0, pw, ph = frame
    return ((b[0] - x0) / pw, 1 - (b[3] - y0) / ph,
            (b[2] - x0) / pw, 1 - (b[1] - y0) / ph)


def _normalized_to_pdf(box, frame) -> dict:
    """A normalized box as the left, bottom, right and top of the PDF's
    user space, as get_text_bounded takes them."""
    x0, y0, pw, ph = frame
    return {"left": x0 + box[0] * pw, "bottom": y0 + (1 - box[3]) * ph,
            "right": x0 + box[2] * pw, "top": y0 + (1 - box[1]) * ph}


def native_orientation(obj) -> "list | None":
    """Flips that make an embedded image face the way the page draws it, or
    None when the caller should render the region instead.

    A negative scale in the placement matrix flips the stored raster; the
    thumbnail confirmation check does not catch an inverted image. Rotation
    or skew (b or c non-zero) is declined.
    """
    try:
        m = obj.get_matrix()
    except Exception:
        return None
    if abs(m.b) > 1e-6 or abs(m.c) > 1e-6:
        return None
    ops = []
    if m.d < 0:
        ops.append(Image.FLIP_TOP_BOTTOM)
    if m.a < 0:
        ops.append(Image.FLIP_LEFT_RIGHT)
    return ops


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0
