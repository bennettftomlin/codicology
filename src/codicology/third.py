"""A third reader (GLM-OCR), for the scanned equations and table figures the
first two readers disagree on. It reads one block at a time, cut out by the
first reader's layout. Not part of this package: its two .gguf files are found
at $CODICOLOGY_THIRD_MODEL / $CODICOLOGY_THIRD_MMPROJ, else in
~/.cache/codicology/third/, and it runs on the same llama-server.
"""
from __future__ import annotations

import os
import re

from . import second as _second

NAME = "glm-ocr"
MODEL_ENV = "CODICOLOGY_THIRD_MODEL"
MMPROJ_ENV = "CODICOLOGY_THIRD_MMPROJ"
DEFAULT_DIR = os.path.expanduser("~/.cache/codicology/third")

# The model's task prompt: it knows text, formula and table.
FORMULA = "Formula Recognition:"
# Margin round the block's box, as fractions of the page. Kept small
# vertically: the lines of a system of equations stand close, and a taller
# crop takes in the line before.
PAD_X, PAD_Y = 0.012, 0.004
MAX_TOKENS = 1536
TABLE = "Table Recognition:"
TABLE_MAX_TOKENS = 6000


def model_files() -> "tuple[str, str] | None":
    """The model and its projector, or None where there is no third reader."""
    return _second.model_files(DEFAULT_DIR, MODEL_ENV, MMPROJ_ENV)


def available() -> bool:
    return model_files() is not None and _second.server_binary() is not None


class ThirdReader(_second.SecondReader):
    """GLM-OCR behind a llama-server of its own, asked for a formula."""

    name = NAME
    prompt = FORMULA
    long_side = None            # a block is small: it is sent as it is cut
    max_tokens = MAX_TOKENS

    def __init__(self, model: "str | None" = None, mmproj: "str | None" = None,
                 server: "str | None" = None):
        if model is None or mmproj is None:
            found = model_files()
            if found is None:
                raise RuntimeError(
                    "no third reader is installed: put the model's two .gguf "
                    f"files in {DEFAULT_DIR}, or name them in ${MODEL_ENV} "
                    f"and ${MMPROJ_ENV}")
            model, mmproj = found
        super().__init__(model, mmproj, server)


def crop_box(size: "tuple[int, int]", box) -> "tuple[int, int, int, int]":
    """A block's box in pixels on a page of this size, with its margin."""
    w, h = size
    x0, y0, x1, y1 = box
    return (int(max(0.0, x0 - PAD_X) * w), int(max(0.0, y0 - PAD_Y) * h),
            int(min(1.0, x1 + PAD_X) * w), int(min(1.0, y1 + PAD_Y) * h))


def formula(answer: "str | None") -> "str | None":
    """The TeX of the reader's answer, without the marks it sets it off by."""
    if not answer:
        return None
    t = re.sub(r"\$\$|\\\[|\\\]", " ", answer).strip()
    return t or None
