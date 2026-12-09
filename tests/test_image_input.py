"""Building a book from photographs: collect_image_paths, group_burst, pages_from_images."""
import os

import cv2
import numpy as np
import pytest


# Shots of one resting spread differ by a fraction of a grey level; different spreads by ten or more.
RESTING = 5.0


def build_pages(vtb, image_paths, tmp_path, name="pages", **kw):
    pages_dir = tmp_path / name
    pages_dir.mkdir(exist_ok=True)
    opts = dict(min_area_ratio=0.15, rotate=0, no_warp=False, enhance=False,
                deskew=False, split_spreads=True, burst_threshold=RESTING)
    opts.update(kw)
    return vtb.pages_from_images(image_paths, str(pages_dir), **opts)


def stems(page_ids):
    return [pid.rsplit("p", 1)[0] for pid in page_ids]


def test_photographs_are_ordered_by_filename_not_by_timestamp(vtb, make_page, tmp_path):
    folder = tmp_path / "outoforder"
    folder.mkdir()
    names = ["IMG_0009.jpg", "IMG_0001.jpg", "IMG_0010.jpg", "IMG_0002.jpg"]
    for age, name in enumerate(names):  # written, and stamped, in the wrong order
        p = folder / name
        cv2.imwrite(str(p), make_page())
        os.utime(p, (1_600_000_000 - age * 3600,) * 2)

    got = [os.path.basename(p) for p in vtb.collect_image_paths(str(folder))]
    assert got == ["IMG_0001.jpg", "IMG_0002.jpg", "IMG_0009.jpg", "IMG_0010.jpg"]


def test_non_images_and_lookalike_directories_are_ignored(vtb, make_page, tmp_path):
    folder = tmp_path / "mixed"
    folder.mkdir()
    cv2.imwrite(str(folder / "IMG_0001.jpg"), make_page())
    cv2.imwrite(str(folder / "IMG_0002.png"), make_page())
    (folder / "notes.txt").write_text("page 41 is smudged")
    (folder / ".DS_Store").write_bytes(b"\x00\x01")
    (folder / "IMG_9999.mov").write_bytes(b"\x00\x01")
    (folder / "contact_sheet.jpg").mkdir()  # a directory that ends .jpg

    got = [os.path.basename(p) for p in vtb.collect_image_paths(str(folder))]
    assert got == ["IMG_0001.jpg", "IMG_0002.png"]


def test_extension_match_ignores_case(vtb, make_page, tmp_path):
    folder = tmp_path / "shouty"
    folder.mkdir()
    cv2.imwrite(str(folder / "IMG_0001.JPG"), make_page())
    cv2.imwrite(str(folder / "IMG_0002.PNG"), make_page())

    got = [os.path.basename(p) for p in vtb.collect_image_paths(str(folder))]
    assert got == ["IMG_0001.JPG", "IMG_0002.PNG"]


def test_a_glob_selects_a_subset_of_a_folder(vtb, make_page, tmp_path):
    folder = tmp_path / "shoot"
    folder.mkdir()
    for name in ("IMG_0001.jpg", "IMG_0002.jpg", "SCAN_0001.jpg"):
        cv2.imwrite(str(folder / name), make_page())

    got = [os.path.basename(p) for p in vtb.collect_image_paths(str(folder / "IMG_*.jpg"))]
    assert got == ["IMG_0001.jpg", "IMG_0002.jpg"]


def test_empty_folder_exits_rather_than_building_an_empty_book(vtb, tmp_path):
    empty = tmp_path / "nothing_here"
    empty.mkdir()

    with pytest.raises(SystemExit) as exc:
        vtb.collect_image_paths(str(empty))
    assert str(empty) in str(exc.value)


def test_three_shots_of_four_spreads_make_four_groups(vtb, make_spread, write_images):
    frames = []
    for k, shift in enumerate([0, 45, 95, 140]):
        for jitter in (0, 2, 1):
            frames.append(make_spread(k, shift=shift + jitter))
    paths = vtb.collect_image_paths(write_images(frames, "bursts"))

    assert vtb.group_burst(paths) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]


def test_mid_turn_shot_forms_its_own_group(vtb, make_spread, write_images):
    frames = [make_spread(0, shift=0), make_spread(0, shift=0, blur=1),
              make_spread(0, shift=110, blur=61),  # the leaf in the air
              make_spread(1, shift=45), make_spread(1, shift=46)]
    paths = vtb.collect_image_paths(write_images(frames, "midturn"))

    assert vtb.group_burst(paths) == [[0, 1], [2], [3, 4]]


def test_identical_spread_seen_again_later_is_not_folded_into_the_earlier_group(
        vtb, make_spread, write_images):
    frames = [make_spread(0, shift=0), make_spread(1, shift=95), make_spread(0, shift=0)]
    paths = vtb.collect_image_paths(write_images(frames, "revisit"))

    assert vtb.group_burst(paths, threshold=RESTING) == [[0], [1], [2]]


def test_every_photograph_lands_in_exactly_one_group_in_order(
        vtb, make_spread, write_images):
    frames = [make_spread(k // 2, shift=(k // 2) * 50 + k % 2) for k in range(9)]
    paths = vtb.collect_image_paths(write_images(frames, "partition"))

    groups = vtb.group_burst(paths, threshold=RESTING)
    assert [i for g in groups for i in g] == list(range(len(paths)))
    assert all(g == list(range(g[0], g[-1] + 1)) for g in groups)


def test_single_photograph_is_a_single_group(vtb, make_spread, write_images):
    paths = vtb.collect_image_paths(write_images([make_spread(0)], "lonely"))

    assert vtb.group_burst(paths) == [[0]]
    assert vtb.group_burst([]) == []


def test_explicit_threshold_keeps_deliberate_shots_apart(vtb, make_spread, write_images):
    frames = [make_spread(k, shift=s) for k, s in enumerate([0, 45, 95, 140, 190, 240])]
    paths = vtb.collect_image_paths(write_images(frames, "deliberate_fixed"))

    assert vtb.group_burst(paths, threshold=RESTING) == [[0], [1], [2], [3], [4], [5]]


def test_one_deliberate_shot_per_page_stays_one_group_each(
        vtb, make_spread, write_images):
    frames = [make_spread(k, shift=s) for k, s in enumerate([0, 45, 95, 140, 190, 240])]
    paths = vtb.collect_image_paths(write_images(frames, "deliberate"))

    assert vtb.group_burst(paths) == [[0], [1], [2], [3], [4], [5]]


def test_page_ids_are_taken_from_the_source_filename(vtb, make_spread, write_images,
                                                     tmp_path):
    paths = vtb.collect_image_paths(write_images([make_spread(0)], "named"))

    page_paths, page_ids = build_pages(vtb, paths, tmp_path)
    assert page_ids == ["IMG_0000p0", "IMG_0000p1"]
    assert len(page_paths) == len(page_ids)
    assert all(os.path.exists(p) for p in page_paths)


def test_spread_is_split_into_two_pages_at_the_gutter(vtb, make_spread, write_images,
                                                      tmp_path):
    paths = vtb.collect_image_paths(write_images([make_spread(0)], "spread"))

    page_paths, page_ids = build_pages(vtb, paths, tmp_path)
    assert len(page_paths) == 2
    halves = [cv2.imread(p) for p in page_paths]
    total = sum(h.shape[1] for h in halves)
    for h in halves:
        assert h.shape[0] > h.shape[1]
        assert 0.4 < h.shape[1] / total < 0.6
    assert page_ids == ["IMG_0000p0", "IMG_0000p1"]


def test_split_is_opt_in_so_a_spread_can_be_kept_whole(vtb, make_spread, write_images,
                                                       tmp_path):
    paths = vtb.collect_image_paths(write_images([make_spread(0)], "whole"))

    page_paths, page_ids = build_pages(vtb, paths, tmp_path, split_spreads=False)
    assert page_ids == ["IMG_0000p0"]
    img = cv2.imread(page_paths[0])
    assert img.shape[1] > img.shape[0]


def test_burst_of_a_resting_spread_yields_one_pair_of_pages(vtb, make_spread,
                                                            write_images, tmp_path):
    frames = []
    for k, shift in enumerate([0, 95]):
        for jitter in (0, 2, 1):
            frames.append(make_spread(k, shift=shift + jitter))
    paths = vtb.collect_image_paths(write_images(frames, "burstpages"))

    page_paths, page_ids = build_pages(vtb, paths, tmp_path)
    assert len(page_paths) == 4
    assert [pid[-2:] for pid in page_ids] == ["p0", "p1", "p0", "p1"]
    left, right = stems(page_ids)[:2], stems(page_ids)[2:]
    assert left[0] == left[1] and right[0] == right[1]
    assert left[0] != right[0]


def test_sharpest_shot_of_a_burst_is_the_one_kept(vtb, make_spread, write_images,
                                                  tmp_path):
    frames = [make_spread(0, blur=9), make_spread(0), make_spread(0, blur=5)]
    paths = vtb.collect_image_paths(write_images(frames, "sharpest"))

    page_paths, page_ids = build_pages(vtb, paths, tmp_path, burst_threshold=3.0)
    assert len(page_ids) == 2
    assert set(stems(page_ids)) == {"IMG_0001"}  # not IMG_0000, the first


def test_unreadable_photograph_is_skipped_without_shifting_the_rest(
        vtb, make_spread, write_images, tmp_path):
    folder = write_images([make_spread(0), make_spread(1, shift=95)], "corrupt")
    open(os.path.join(folder, "IMG_0000b.jpg"), "wb").write(b"not an image at all")
    paths = vtb.collect_image_paths(folder)
    assert len(paths) == 3

    page_paths, page_ids = build_pages(vtb, paths, tmp_path)
    assert page_ids == ["IMG_0000p0", "IMG_0000p1", "IMG_0001p0", "IMG_0001p1"]
    assert [os.path.basename(p) for p in page_paths] == [
        f"page_{i:04d}.jpg" for i in range(4)]
    assert all(cv2.imread(p) is not None for p in page_paths)


def test_portrait_photograph_of_a_single_page_is_not_split(vtb, make_page,
                                                           write_images, tmp_path):
    paths = vtb.collect_image_paths(write_images([make_page()], "singles"))

    page_paths, page_ids = build_pages(vtb, paths, tmp_path)
    assert page_ids == ["IMG_0000p0"]
    img = cv2.imread(page_paths[0])
    assert img.shape[0] > img.shape[1]


def test_written_pages_are_real_images_at_print_resolution(vtb, make_spread,
                                                           write_images, tmp_path):
    from PIL import Image

    paths = vtb.collect_image_paths(write_images([make_spread(0)], "resolution"))
    page_paths, _ = build_pages(vtb, paths, tmp_path)

    for p in page_paths:
        with Image.open(p) as im:
            assert im.format == "JPEG"
            assert im.info.get("dpi") == (300, 300)
            assert min(im.size) > 100
            assert np.asarray(im).std() > 1.0
