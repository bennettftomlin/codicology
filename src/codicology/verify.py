"""Check a built EPUB against the source PDF's own text and say whether any
page went missing: pages where the source has words and we have none.

Usage: codicology verify book.epub source.pdf
"""
import re
import sys

import pypdfium2 as pdfium

from . import binding

WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")

try:
    with open("/usr/share/dict/words") as _fh:
        _WORDS = {w.strip().lower() for w in _fh}
except OSError:                      # no dictionary: judge every layer real
    _WORDS = None


class _Everything:
    def __contains__(self, _):
        return True


# How much of an absent page must be elsewhere in the book before it stops
# counting as a hole. High on purpose: the check must not make excuses.
RESCAN_COVERAGE = 0.75


def shingles(words, k: int = 6) -> set:
    """A page as its overlapping word-runs, for recognising it again."""
    w = [x.lower() for x in words]
    return {tuple(w[j:j + k]) for j in range(max(0, len(w) - k + 1))}


def covered_elsewhere(page_words, kept: list) -> float:
    """How much of this page is already present on some page we kept."""
    mine = shingles(page_words)
    if not mine:
        return 0.0
    return max((len(mine & k) / len(mine) for k in kept), default=0.0)


if _WORDS is None:
    _WORDS = _Everything()


# How the build marks a page it shows as a picture of itself.
AS_PRINTED = re.compile(r'<img\b[^>]*\balt="Page \d+, as printed"')


def main(epub_path, pdf_path):
    # 0 is clean, 1 is "LOOK AT THIS", a crash is 2 so it is not read as one.
    try:
        return _main(epub_path, pdf_path)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"verify could not run: {type(exc).__name__}: {exc}")
        return 2


def _main(epub_path, pdf_path):
    pdf = pdfium.PdfDocument(pdf_path)

    # a scan keeps a picture of the whole page behind its text
    scanned = 0
    for i in range(min(len(pdf), 12)):
        pg = pdf[i]
        pw, ph = pg.get_size()
        for o in pg.get_objects():
            if isinstance(o, pdfium.PdfImage):
                try:
                    b = o.get_bounds()
                except Exception:
                    continue
                if ((b[2] - b[0]) * (b[3] - b[1])) / max(1e-6, pw * ph) >= 0.9:
                    scanned += 1
                    break
    kind = "scan (its layer is another OCR)" if scanned > 6 else "born-digital"

    ours = {}
    as_printed = set()      # pages the build chose to show as themselves
    for i, body in binding.page_bodies(epub_path).items():
        ours[i] = WORD.findall(re.sub(r"<[^>]+>", " ", body))
        if AS_PRINTED.search(body):
            as_printed.add(i)

    kept = [shingles(v) for v in ours.values() if len(v) >= 25]

    tot_o = tot_l = 0
    holes, rescanned, shown = [], [], []
    for i in range(len(pdf)):
        lw = WORD.findall(pdf[i].get_textpage().get_text_bounded())
        ow = ours.get(i, [])
        tot_o += len(ow)
        tot_l += len(lw)
        # A hole: the source has words and we have none. Not a hole if the
        # layer is scanner noise (too few dictionary words), or the source
        # captured the leaf twice and we kept the other copy.
        if ow or len(lw) < 25:
            continue
        real = sum(1 for w in lw if len(w) > 2 and w.lower() in _WORDS)
        if real < max(8, len(lw) // 4):
            continue
        elsewhere = covered_elsewhere(lw, kept)
        if elsewhere >= RESCAN_COVERAGE:
            rescanned.append((i, elsewhere))
        elif scanned > 6 and i in as_printed:
            # On a scan the layer is just another reading, so a page shown as
            # a picture is no loss; on born-digital it is still a hole.
            shown.append((i, len(lw)))
        else:
            holes.append((i, len(lw), " ".join(lw[:9])))

    print(f"source looks {kind}")
    print(f"words: ours {tot_o}  source layer {tot_l}  "
          f"ratio {tot_o / max(1, tot_l):.2f}")
    print(f"pages where the source has text and we have none: {len(holes)}")
    for i, n, head in holes[:12]:
        print(f"   p{i}: {n} layer words :: {head!r}")
    if len(holes) > 12:
        print(f"   … and {len(holes) - 12} more")
    # The hole check's exemptions are always reported.
    if shown:
        print(f"pages shown as pictures of themselves, where the scan's "
              f"layer has words: {len(shown)} -> "
              + ", ".join(f"p{i} ({n} layer words)" for i, n in shown[:12])
              + (", …" if len(shown) > 12 else ""))
    if rescanned:
        print(f"pages the source captured twice, kept once: {len(rescanned)}"
              + " -> " + ", ".join(f"p{i} ({s:.2f} of it is elsewhere)"
                                   for i, s in rescanned[:8]))
    missing = [i for i in range(len(pdf)) if i not in ours]
    print(f"pages absent from the EPUB entirely: {len(missing)}"
          + (f" -> {missing[:12]}" if missing else ""))
    bad = len(holes) > 0
    print("VERDICT:", "LOOK AT THIS" if bad else "no holes found")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
