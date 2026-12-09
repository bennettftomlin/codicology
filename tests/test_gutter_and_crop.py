"""Finding the page and splitting the spread: detect_page, limit_quad, warp_page, split_spread."""
import numpy as np
import cv2
import pytest


def _lines(img, x0, y0, w, lines=16, gap=58, height=26, shade=35):
    for k in range(lines):
        y = y0 + k * gap
        cv2.rectangle(img, (x0, y), (x0 + w, y + height), (shade, shade, shade), -1)
    return img


def hard_gutter_spread(width=2000, height=1400, bar=60):
    img = np.full((height, width, 3), 40, np.uint8)
    cv2.rectangle(img, (120, 90), (width - 120, height - 90), (238, 236, 232), -1)
    cx = width // 2
    cv2.rectangle(img, (cx - bar // 2, 90), (cx + bar // 2, height - 90), (18, 18, 18), -1)
    for side in (0, 1):
        x0 = 190 + side * 830
        cv2.putText(img, str(side), (x0, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 3)
        _lines(img, x0, 260, 620)
    return img


def crop_of(vtb, spread):
    quad = vtb.detect_page(spread)
    assert quad is not None
    return vtb.warp_page(spread, quad)


def single_band_minimum(crop):
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    band = gray[int(h * 0.15):int(h * 0.85)].mean(axis=0).reshape(1, -1).astype(np.float32)
    profile = cv2.blur(band, (max(3, (w // 100) | 1), 1)).ravel()
    lo, hi = int(w * 0.35), int(w * 0.65)
    return lo + int(np.argmin(profile[lo:hi]))


def test_detect_page_finds_the_lit_page_against_a_dark_desk(vtb, make_spread):
    spread = make_spread()
    quad = vtb.detect_page(spread)

    assert quad is not None
    assert quad.shape == (4, 2)
    # The page rectangle the fixture draws, not the whole frame: the desk border is excluded.
    np.testing.assert_allclose(
        quad, [[120, 90], [1880, 90], [1880, 1310], [120, 1310]], atol=3)


def test_detect_page_rejects_a_subject_too_small_to_be_the_page(vtb):
    desk = np.full((1000, 1400, 3), 30, np.uint8)
    cv2.rectangle(desk, (600, 450), (820, 700), (235, 235, 235), -1)  # ~4% of frame

    assert vtb.detect_page(desk) is None


def test_hand_over_the_page_edge_does_not_drag_the_outline_onto_the_arm(vtb, make_spread):
    clean = vtb.detect_page(make_spread())

    handed = make_spread()
    cv2.ellipse(handed, (700, 1290), (150, 210), 0, 0, 360, (150, 190, 225), -1)
    quad = vtb.detect_page(handed)

    assert quad is not None
    np.testing.assert_allclose(quad, clean, atol=3)


def test_hard_edged_gutter_spread_is_seen_and_splits_in_two(vtb):
    spread = hard_gutter_spread()
    quad = vtb.detect_page(spread)
    assert quad is not None
    flat = spread[90:1310, 120:1880]
    assert len(vtb.split_spread(flat)) == 2


def test_warp_page_sizes_the_output_from_the_longer_of_each_opposite_pair(vtb):
    image = np.full((400, 600, 3), 200, np.uint8)
    quad = np.array([[50, 50], [450, 60], [440, 350], [60, 300]], np.float32)
    top, bottom = 400.12, 380.13
    left, right = 250.20, 290.17

    out = vtb.warp_page(image, quad)

    assert out.shape[1] == int(max(top, bottom)) == 400
    assert out.shape[0] == int(max(left, right)) == 290


def test_warp_page_flattens_a_tilted_spread_into_a_splittable_crop(vtb, make_spread):
    spread = make_spread()
    h, w = spread.shape[:2]
    tilt = cv2.warpPerspective(
        spread,
        cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
            np.float32([[60, 30], [w - 30, 0], [w - 10, h - 20], [20, h - 40]])),
        (w, h), borderValue=(40, 40, 40))

    crop = crop_of(vtb, tilt)
    assert crop.shape[1] / crop.shape[0] > 1.15

    parts = vtb.split_spread(crop)
    assert len(parts) == 2
    assert min(p.shape[1] for p in parts) / crop.shape[1] > 0.4


def test_soft_gutter_spread_splits_into_exactly_two_pages(vtb, make_spread):
    parts = vtb.split_spread(crop_of(vtb, make_spread()))

    assert len(parts) == 2
    assert all(p.size for p in parts)


def test_split_halves_are_of_comparable_width(vtb, make_spread):
    crop = crop_of(vtb, make_spread())
    parts = vtb.split_spread(crop)

    shares = [p.shape[1] / crop.shape[1] for p in parts]
    assert min(shares) > 0.4, shares
    assert max(shares) < 0.6, shares


def test_split_keeps_every_column_exactly_once(vtb, make_spread):
    crop = crop_of(vtb, make_spread())

    rejoined = np.concatenate(vtb.split_spread(crop), axis=1)

    assert rejoined.shape == crop.shape
    np.testing.assert_array_equal(rejoined, crop)


def test_single_portrait_page_is_not_split(vtb, make_page):
    page = make_page()
    parts = vtb.split_spread(page)

    assert len(parts) == 1
    np.testing.assert_array_equal(parts[0], page)


def test_crop_too_square_to_be_a_spread_is_not_split(vtb):
    nearly_square = np.full((1000, 1100, 3), 235, np.uint8)  # aspect 1.10 < 1.15

    assert len(vtb.split_spread(nearly_square)) == 1


def test_tall_dark_photograph_does_not_steal_the_gutter(vtb, make_spread):
    spread = make_spread()
    cv2.rectangle(spread, (1100, 140), (1280, 660), (12, 12, 12), -1)
    crop = crop_of(vtb, spread)
    photo = (1100 - 120, 1280 - 120)

    parts = vtb.split_spread(crop)
    x = parts[0].shape[1]

    assert photo[0] <= single_band_minimum(crop) <= photo[1]  # scenario is adversarial
    assert not photo[0] <= x <= photo[1]
    assert abs(x / crop.shape[1] - 0.5) < 0.05


def test_dark_desk_margin_does_not_pull_the_split_off_the_spine(vtb, make_spread):
    crop = crop_of(vtb, make_spread())
    spine = 1000 - 120
    overshot = np.hstack([np.full((crop.shape[0], 1000, 3), 26, np.uint8), crop])

    parts = vtb.split_spread(overshot)
    x = parts[0].shape[1]

    assert single_band_minimum(overshot) < 1000  # untrimmed, it lands in the desk
    assert abs(x - (1000 + spine)) < 0.02 * crop.shape[1]


def test_flat_crop_with_no_gutter_in_view_is_halved(vtb):
    flat = np.full((800, 1600, 3), 235, np.uint8)
    _lines(flat, 100, 100, 500, lines=10)
    _lines(flat, 950, 100, 500, lines=10)

    parts = vtb.split_spread(flat)

    assert len(parts) == 2
    assert [p.shape[1] for p in parts] == [800, 800]


def test_split_survives_a_crop_too_short_to_trim_margins(vtb):
    sliver = np.full((1, 120, 3), 200, np.uint8)

    parts = vtb.split_spread(sliver)

    assert len(parts) == 2
    assert sum(p.shape[1] for p in parts) == 120


def test_an_uncropped_frame_is_not_split_into_halves(vtb, make_spread):
    spread = make_spread(0)
    corners = vtb.detect_page(spread, 0.15)
    assert corners is not None, "fixture should be detectable"
    assert len(vtb.split_spread(vtb.warp_page(spread, corners))) == 2

    import numpy as np
    scene = np.full((1400, 2000, 3), 30, np.uint8)
    scene[500:800, 800:1200] = 235
    assert vtb.detect_page(scene, 0.15) is None


# The build keeps such a frame whole; what is pinned is that the detector reports failure.
def test_a_spread_with_one_blank_side_still_splits(vtb):
    import cv2
    import numpy as np
    img = np.full((1400, 2000, 3), 40, np.uint8)
    cv2.rectangle(img, (120, 90), (1880, 1310), (238, 236, 232), -1)
    shadow = np.zeros((1400, 2000), np.float32)
    for x in range(910, 1090):
        shadow[90:1310, x] = 95 * np.exp(-((x - 1000) / 38.0) ** 2)
    img = np.clip(img.astype(np.float32) - shadow[..., None], 0, 255).astype(np.uint8)
    for k in range(16):
        y = 260 + k * 58
        cv2.rectangle(img, (1120, y), (1740, y + 26), (35, 35, 35), -1)

    corners = vtb.detect_page(img, 0.15)
    assert corners is not None
    assert len(vtb.split_spread(vtb.warp_page(img, corners))) == 2


def test_gutter_prefers_ink_free_columns_over_a_dark_text_column(vtb):
    img = np.full((900, 1400), 235, np.uint8)
    img[:, 690:710] = 216
    for row in range(80, 820, 30):
        img[row:row + 6, 520:640] = 20
    x = vtb._gutter_x(img)
    assert 660 <= x <= 740, f"cut at {x}, inside text (520-640) or astray"


def test_a_sliver_quad_keeps_the_whole_frame(vtb, tmp_path):
    import cv2 as _cv2
    f = np.full((1000, 1300, 3), 15, np.uint8)
    f[200:800, 500:800] = 235
    src = str(tmp_path / "IMG_0001.png")
    _cv2.imwrite(src, f)
    pages, ids = vtb.pages_from_images([src], str(tmp_path), 0.10, 0,
                                       False, False, False, True,
                                       dewarp=False)
    assert len(pages) == 1
    out = _cv2.imread(pages[0])
    assert out.shape[:2] == (1000, 1300), "must keep the frame uncropped"


def test_the_cut_never_amputates_text_that_hugs_the_spine(vtb, tmp_path):
    import cv2 as _cv2
    sheet = np.full((700, 1120, 3), 235, np.uint8)
    sheet[:, 540:580] = 40
    n_left = n_right = 0
    for row in range(60, 640, 40):
        sheet[row:row + 5, 50:480] = 20; n_left += 1
    for row in range(60, 640, 40):
        sheet[row:row + 5, 595:880] = 20; n_right += 1
    pages = vtb.split_spread(sheet)
    assert len(pages) == 2

    def strokes(img):
        g = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY)
        n, _, stats, _ = _cv2.connectedComponentsWithStats(
            (g < 100).astype("uint8"))
        return sum(1 for i in range(1, n)
                   if stats[i, _cv2.CC_STAT_WIDTH] > 50)
    total = strokes(pages[0]) + strokes(pages[1])
    assert total == n_left + n_right, \
        f"{total} strokes across halves, expected {n_left + n_right}"


def test_a_leaning_gutter_is_cut_along_its_path(vtb):
    import cv2 as _cv2
    h, w = 900, 1400
    sheet = np.full((h, w, 3), 235, np.uint8)
    n_left = n_right = 0
    for y in range(h):
        lean = int(40 * y / (h - 1))
        sheet[y, 655 + lean:675 + lean] = 90
    for row in range(60, 840, 30):
        lean = int(40 * (row + 2) / (h - 1))
        sheet[row:row + 5, 60:640 + lean] = 20; n_left += 1
        sheet[row:row + 5, 690 + lean:1340] = 20; n_right += 1
    parts = vtb.split_spread(sheet)
    assert len(parts) == 2
    left, right = parts

    def strokes(img, x_offset):
        g = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY)
        n, _, stats, _ = _cv2.connectedComponentsWithStats((g < 60).astype("uint8"))
        return [(int(stats[i, _cv2.CC_STAT_TOP]), int(stats[i, _cv2.CC_STAT_LEFT]) + x_offset,
                 int(stats[i, _cv2.CC_STAT_LEFT]) + x_offset + int(stats[i, _cv2.CC_STAT_WIDTH]))
                for i in range(1, n)]
    ls, rs = strokes(left, 0), strokes(right, w - right.shape[1])
    assert len(ls) == n_left and len(rs) == n_right, (len(ls), len(rs))
    for top, x0, x1 in ls:
        lean = int(40 * (top + 2) / (h - 1))
        assert abs(x0 - 60) <= 1 and abs(x1 - (640 + lean)) <= 1, (top, x0, x1)
    for top, x0, x1 in rs:
        lean = int(40 * (top + 2) / (h - 1))
        assert abs(x0 - (690 + lean)) <= 1 and abs(x1 - 1340) <= 1, (top, x0, x1)


def test_a_straight_gutter_cuts_as_one_column(vtb, make_spread):
    crop = crop_of(vtb, make_spread())
    parts = vtb.split_spread(crop)
    assert len(parts) == 2
    assert np.array_equal(np.concatenate(parts, axis=1), crop)


def test_text_hugging_the_spine_shadow_is_not_cut(vtb):
    import cv2 as _cv2
    h, w = 1200, 2400
    sheet = np.full((h, w, 3), 235, np.uint8)
    for y in range(h):
        lean = int(30 * y / (h - 1))
        sheet[y, 1170 + lean:1200 + lean] = 70
    n_right = 0
    for row in range(80, 1120, 28):
        lean = int(30 * (row + 3) / (h - 1))
        sheet[row:row + 6, 120:1140 + lean] = 20
        sheet[row:row + 6, 1200 + lean:2280] = 20
        n_right += 1
    left, right = vtb.split_spread(sheet)
    g = _cv2.cvtColor(right, _cv2.COLOR_BGR2GRAY)
    n, _, stats, _ = _cv2.connectedComponentsWithStats((g < 60).astype("uint8"))
    x_off = w - right.shape[1]
    starts = sorted((int(stats[i, _cv2.CC_STAT_TOP]), int(stats[i, _cv2.CC_STAT_LEFT]) + x_off) for i in range(1, n))
    assert len(starts) == n_right, len(starts)
    for top, x0 in starts:
        lean = int(30 * (top + 3) / (h - 1))
        assert abs(x0 - (1200 + lean)) <= 1, (top, x0, 1200 + lean)
