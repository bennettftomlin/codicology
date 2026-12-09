"""Which crops count as figures, and how figures are encoded and written."""
import numpy as np
from PIL import Image
from codicology import reading  # where the reading half looks these up


def paper(width=1400, height=2300, tone=228, grain=4, seed=0):
    """A blank leaf: warm stock with a little grain, the way a scan of one looks."""
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(tone, grain, (height, width)), 0, 255).astype("uint8")
    return Image.fromarray(a).convert("RGB")


def printed(width=440, height=430, seed=1):
    """A halftone-ish plate: real structure at real contrast."""
    rng = np.random.default_rng(seed)
    a = np.full((height, width), 210, dtype="uint8")
    for _ in range(60):
        x, y = rng.integers(0, width - 40), rng.integers(0, height - 40)
        a[y:y + rng.integers(8, 38), x:x + rng.integers(8, 38)] = rng.integers(20, 90)
    return Image.fromarray(a).convert("RGB")


def test_a_blank_leaf_is_not_a_figure(vtb):
    assert vtb.figure_has_content(paper()) is False


def test_a_printed_plate_is_a_figure(vtb):
    assert vtb.figure_has_content(printed()) is True


def test_the_two_populations_sit_far_apart(vtb, tmp_path):
    def detail(im):
        from PIL import ImageFilter
        g = im.convert("L")
        a = np.asarray(g, dtype=np.float32)
        bg = np.asarray(g.filter(ImageFilter.GaussianBlur(9)), dtype=np.float32)
        return float(((bg - a) > 12).mean())

    blanks = [detail(paper(seed=s, tone=t)) for s in range(3) for t in (215, 228, 240)]
    reals = [detail(printed(seed=s)) for s in range(3)]
    assert max(blanks) < vtb.FIGURE_MIN_DETAIL < min(reals)
    assert min(reals) > max(blanks) * 20


def test_a_dark_but_featureless_page_is_still_blank(vtb):
    # Tan or shadowed stock is dark in absolute terms; the measure is relative to local background.
    assert vtb.figure_has_content(paper(tone=150)) is False


def test_a_crop_too_small_to_hold_anything_is_dropped(vtb):
    assert vtb.figure_has_content(Image.new("RGB", (4, 4), "white")) is False


def test_an_unreadable_image_is_kept_for_a_human_to_judge(vtb):
    class Broken:
        width = height = 100

        def convert(self, _mode):
            raise OSError("truncated")

    # Erring toward keeping: a wrongly dropped figure is gone silently.
    assert vtb.figure_has_content(Broken()) is True


def test_a_page_with_neither_text_nor_picture_is_droppable(vtb):
    bodies = ["<p>real text</p>", "", "   ", '<figure><img src="x.jpg"/></figure>',
              "<p>more text</p>"]
    blank = {i for i, b in enumerate(bodies)
             if not vtb._strip_tags(b).strip() and "<img" not in b}
    assert blank == {1, 2}


def test_a_page_whose_only_content_is_a_picture_is_kept(vtb):
    body = '<figure><img src="plate.jpg" alt="Figure"/></figure>'
    assert not vtb._strip_tags(body).strip()
    assert "<img" in body


def test_a_caption_orphaned_by_a_dropped_blank_image_keeps_its_page(vtb):
    # A plate's caption sometimes sits on the facing blank; losing it would leave the plate unexplained.
    body = "<p>Altgeld in 1893, from a photograph</p>"
    assert vtb._strip_tags(body).strip()


def _boxed_structure_page(box=(500, 700, 1300, 1050), fill=False, border=True):
    import cv2
    img = np.full((2400, 1700), 255, dtype="uint8")
    for k in range(40):
        y = 200 + k * 52
        cv2.rectangle(img, (150, y), (1550, y + 24), 40, -1)
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0 - 10, y0 - 10), (x1 + 10, y1 + 10), 255, -1)
    if border:
        cv2.rectangle(img, (x0, y0), (x1, y1), 0, 3)
    if fill:
        cv2.rectangle(img, (x0 + 6, y0 + 6), (x1 - 6, y1 - 6), 30, -1)
    else:
        # sparse strokes: a structure diagram's kind of ink
        cv2.line(img, (x0 + 60, y0 + 60), (x1 - 80, y1 - 90), 0, 3)
        cv2.line(img, (x0 + 60, y1 - 90), (x1 - 80, y0 + 60), 0, 3)
        cv2.putText(img, "CH3O", (x0 + 40, (y0 + y1) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, 0, 2)
    return Image.fromarray(img).convert("RGB")


def test_a_ruled_box_with_sparse_strokes_is_found(vtb):
    boxes = vtb.find_ruled_boxes(_boxed_structure_page())
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    assert abs(x0 - 500) < 25 and abs(y1 - 1050) < 25


def test_a_page_of_plain_text_yields_no_boxes(vtb):
    import cv2
    img = np.full((2400, 1700), 255, dtype="uint8")
    for k in range(40):
        y = 200 + k * 52
        cv2.rectangle(img, (150, y), (1550, y + 24), 40, -1)
    assert vtb.find_ruled_boxes(Image.fromarray(img).convert("RGB")) == []


def test_a_filled_box_is_not_mistaken_for_a_drawing(vtb):
    assert vtb.find_ruled_boxes(_boxed_structure_page(fill=True)) == []


def test_a_region_already_claimed_as_a_figure_is_not_added_twice(vtb):
    page = _boxed_structure_page()
    claimed = [(480.0, 680.0, 1320.0, 1070.0)]
    assert vtb.find_ruled_boxes(page, claimed) == []


def test_an_unruled_structure_would_not_be_found(vtb):
    # The detector keys on the border; without it a drawing is indistinguishable from the paragraph beside it.
    assert vtb.find_ruled_boxes(_boxed_structure_page(border=False)) == []


def test_a_cmyk_plate_can_be_encoded_both_ways(vtb):
    import io
    from PIL import Image
    cmyk = Image.new("CMYK", (40, 30), (0, 120, 200, 8))
    out = vtb._encodable(cmyk)
    assert out.mode == "RGB"
    out.save(io.BytesIO(), "PNG", optimize=True)
    out.save(io.BytesIO(), "JPEG", quality=88)


def test_alpha_is_composited_onto_white_not_dropped(vtb):
    import io
    from PIL import Image
    img = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    out = vtb._encodable(img)
    assert out.mode == "RGB"
    assert out.getpixel((5, 5)) == (255, 255, 255), "transparent must read white"
    out.save(io.BytesIO(), "JPEG", quality=88)


def test_an_already_encodable_image_is_passed_through_untouched(vtb):
    from PIL import Image
    rgb = Image.new("RGB", (8, 8), (10, 20, 30))
    assert vtb._encodable(rgb) is rgb
    grey = Image.new("L", (8, 8), 128)
    assert vtb._encodable(grey) is grey


def _flesh(h=120, w=60, seed=3):
    import numpy as np
    skin = np.zeros((h, w, 3), np.uint8)
    skin[:, :, 0] = 205; skin[:, :, 1] = 150; skin[:, :, 2] = 125
    rng = np.random.default_rng(seed)
    return np.clip(skin + rng.integers(-12, 12, skin.shape), 0, 255).astype(np.uint8)


def test_a_thumb_is_not_a_figure(vtb):
    from PIL import Image
    import numpy as np
    assert vtb.figure_is_a_hand(Image.fromarray(_flesh()))
    paper = np.full((120, 60, 3), 235, np.uint8)
    paper[40:80, 10:50] = 20                                          # an inked plate
    assert not vtb.figure_is_a_hand(Image.fromarray(paper))


def test_skin_colour_alone_does_not_condemn_a_picture(vtb):
    import numpy as np
    from PIL import Image
    # a plate printed on tanned stock: skin-coloured ground, fine dark lines
    plate = _flesh(160, 160, seed=5)
    plate[::6, :] = 40                       # ruled lines, thinner than the kernel
    assert not vtb.figure_is_a_hand(Image.fromarray(plate))
    # and a halftone's dots do it too
    dotted = _flesh(160, 160, seed=7)
    dotted[::5, ::5] = 30
    assert not vtb.figure_is_a_hand(Image.fromarray(dotted))


def test_a_blank_leaf_is_not_called_a_hand(vtb):
    import numpy as np
    from PIL import Image
    blank = np.full((120, 60, 3), 238, np.uint8)
    assert not vtb.figure_is_a_hand(Image.fromarray(blank))


class _Watched:
    """A figure that notes how it was asked to save itself."""
    def __init__(self, im):
        self.im, self.saves = im, []

    def save(self, fh, fmt, **kw):
        self.saves.append((fmt, kw))
        self.im.save(fh, fmt, **kw)


def _exhaustive(im):
    import io
    jb, pb = io.BytesIO(), io.BytesIO()
    im.save(jb, "JPEG", quality=88)
    im.save(pb, "PNG", optimize=True)
    return ((pb.getvalue(), "png", "image/png")
            if len(pb.getvalue()) <= len(jb.getvalue())
            else (jb.getvalue(), "jpg", "image/jpeg"))


def _line_art():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (600, 400), "white")
    d = ImageDraw.Draw(im)
    for k in range(12):
        d.line((20, 30 + 30 * k, 580, 30 + 30 * k), fill="black", width=2)
        d.rectangle((40 + 45 * k, 60, 70 + 45 * k, 340), outline="black")
    return im


def _photograph():
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(7)
    return Image.fromarray(rng.integers(0, 256, (400, 600, 3), dtype=np.uint8))


def test_line_art_is_still_a_png_and_the_same_png(vtb):
    watched = _Watched(_line_art())
    got = vtb.encode_figure(watched)
    assert got[1:] == ("png", "image/png")
    assert got == _exhaustive(_line_art())
    assert ("PNG", {"optimize": True}) in watched.saves


def test_a_photograph_is_a_jpeg_without_the_slow_png_being_written(vtb):
    watched = _Watched(_photograph())
    got = vtb.encode_figure(watched)
    assert got[1:] == ("jpg", "image/jpeg")
    assert got == _exhaustive(_photograph())
    assert ("PNG", {"optimize": True}) not in watched.saves
    assert [fmt for fmt, _ in watched.saves] == ["JPEG", "PNG"]


class _FigureBackend:
    """Three pages: each a line of prose, then pictures cut from the page."""
    batch_size = 4
    name = "fake"
    langs = ["en"]

    def __init__(self, vtb, plan):
        self.vtb, self.plan, self.at = vtb, plan, 0

    def run_items(self, images):
        out = []
        for _ in images:
            items = [self.vtb.PageItem(html=f"<p>Page {self.at} of the album.</p>",
                                       label="Text")]
            items += [self.vtb.PageItem(figure=make(), label="Picture",
                                        box=(0.1, 0.2, 0.9, 0.8))
                      for make in self.plan[self.at]]
            out.append(items)
            self.at += 1
        return out


def test_a_books_figures_come_out_in_order_whatever_order_they_finish(
        vtb, tmp_path, monkeypatch):
    import re
    import zipfile
    from PIL import Image
    paths = []
    for i in range(3):
        p = tmp_path / f"page_{i:04d}.png"
        Image.new("RGB", (300, 400), (250 - i, 250, 250)).save(p)
        paths.append(str(p))
    # no two alike: a picture that repeats from page to page is taken for
    # a printer's ornament and dropped
    def photo(seed):
        import numpy as np
        return lambda: Image.fromarray(np.random.default_rng(seed).integers(
            0, 256, (240, 320, 3), dtype=np.uint8))

    def drawing(n):
        def make():
            from PIL import ImageDraw
            im = Image.new("RGB", (320, 240), "white")
            d = ImageDraw.Draw(im)
            for k in range(n + 3):
                d.rectangle((10 + 14 * k, 20 + 5 * n, 18 + 14 * k, 200 - 9 * k),
                            outline="black")
            return im
        return make

    plan = [[photo(1), drawing(1), photo(2)],
            [drawing(k) for k in range(2, 6)],
            [photo(3), drawing(6)]]
    want = [vtb.encode_figure(make()) for page in plan for make in page]

    monkeypatch.setattr(reading, "FIGURE_ENCODERS", 2)     # so that some must wait
    out = tmp_path / "album.epub"
    vtb.build_epub(paths, str(out), _FigureBackend(vtb, plan), "Album", False,
                   dedupe=False, drop_blank=False)

    z = zipfile.ZipFile(out)
    names = [f"EPUB/images/fig_{k:04d}.{ext}"
             for k, (_data, ext, _mime) in enumerate(want)]
    assert [n for n in z.namelist() if "/images/fig_" in n] == names
    assert [z.read(n) for n in names] == [data for data, _e, _m in want]
    assert {n.rsplit(".", 1)[1] for n in names} == {"png", "jpg"}
    pages = "".join(z.read(f"EPUB/page_{i:04d}.xhtml").decode() for i in range(3))
    assert re.findall(r'src="(images/fig_\d{4}\.\w+)"', pages) == \
           [n[len("EPUB/"):] for n in names]
    for member in z.namelist():
        assert b".encoding" not in z.read(member), member
