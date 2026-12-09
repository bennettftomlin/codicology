"""Stable page ids and selectors survive re-extraction."""
import json

import pytest


def finish(vtb, fake_img2pdf, paths, tmp_path, name="book.pdf", **kw):
    out = tmp_path / name
    vtb._finish(paths, str(out), None, None, "Book", False, fake_img2pdf, **kw)
    return list(fake_img2pdf.pages)


def named(result_paths, paths, ids):
    lookup = dict(zip(paths, ids))
    return [lookup[p] for p in result_paths]


def test_page_id_from_video_names_the_run_and_the_half(vtb):
    assert vtb.page_id(60, 1) == "r060p1"
    assert vtb.page_id(60, 0) == "r060p0"
    assert vtb.page_id(0, 0) == "r000p0"
    assert vtb.page_id(7, 0) == "r007p0"


def test_page_id_pads_the_run_ordinal_but_never_truncates_it(vtb):
    # Zero padding is only for sorting; a book with over a thousand runs still gets distinct ids.
    assert vtb.page_id(9, 0) == "r009p0"
    assert vtb.page_id(1234, 0) == "r1234p0"
    assert vtb.page_id(1234, 0) != vtb.page_id(234, 0)


def test_page_id_from_photograph_keeps_the_filename_stem(vtb):
    assert vtb.page_id("IMG_4471", 0) == "IMG_4471p0"
    assert vtb.page_id("IMG_4471", 1) == "IMG_4471p1"


def test_page_id_is_never_a_bare_number_so_it_cannot_be_read_as_a_position(vtb):
    # The part suffix keeps the namespaces apart, even for an all-digit filename.
    for made in (vtb.page_id(60, 1), vtb.page_id(4471, 0),
                 vtb.page_id("IMG_4471", 0), vtb.page_id("4471", 0)):
        assert not vtb.POSITIONAL.match(made), made


@pytest.mark.parametrize("tok", ["0", "7", "42", "123"])
def test_positional_matches_a_bare_integer(vtb, tok):
    assert vtb.POSITIONAL.match(tok)


@pytest.mark.parametrize("tok", ["r060p1", "IMG_4471p0", "4471p0", "", "3a",
                                 "-1", "1.0", "p1"])
def test_positional_rejects_anything_that_is_not_a_bare_integer(vtb, tok):
    assert not vtb.POSITIONAL.match(tok)


def test_bare_integer_selects_by_position_without_any_page_map(vtb):
    assert vtb.resolve_selector("3", None) == 3
    assert vtb.resolve_selector("0", None) == 0


def test_bare_integer_still_means_position_even_when_a_page_map_exists(vtb):
    ids = ["r000p0", "r001p0", "r002p0"]
    assert vtb.resolve_selector("1", ids) == 1


def test_id_selects_by_source_not_position(vtb):
    ids = ["r000p0", "r001p0", "r001p1", "IMG_4471p0"]
    assert vtb.resolve_selector("r001p1", ids) == 2
    assert vtb.resolve_selector("IMG_4471p0", ids) == 3


def test_id_survives_reextraction_where_a_position_silently_shifts(vtb):
    first = ["r000p0", "r001p0", "r002p0", "r003p0"]
    again = ["r000p0", "r001p0", "r001p1", "r002p0", "r003p0"]

    assert vtb.resolve_selector("r003p0", first) == 3
    assert vtb.resolve_selector("r003p0", again) == 4

    assert vtb.resolve_selector("3", first) == 3
    assert vtb.resolve_selector("3", again) == 3
    assert again[vtb.resolve_selector("3", again)] == "r002p0"


def test_id_without_a_page_map_raises_pointing_at_the_way_to_get_one(vtb):
    with pytest.raises(ValueError, match="no page map is available") as exc:
        vtb.resolve_selector("r060p1", None)
    assert "--page-map" in str(exc.value)


def test_empty_page_map_counts_as_no_page_map(vtb):
    with pytest.raises(ValueError, match="no page map is available"):
        vtb.resolve_selector("r060p1", [])


def test_unknown_id_raises_naming_the_page_that_was_asked_for(vtb):
    with pytest.raises(ValueError, match="no page r099p0 in this book"):
        vtb.resolve_selector("r099p0", ["r000p0", "r001p0"])


def test_selector_ignores_whitespace_around_the_token(vtb):
    ids = ["r000p0", "r001p0"]
    assert vtb.resolve_selector("  r001p0 ", ids) == 1
    assert vtb.resolve_selector(" 1 ", None) == 1


def test_page_map_found_beside_the_pdf_as_book_pdf_pages_json(vtb, tmp_path):
    pdf = tmp_path / "book.pdf"
    (tmp_path / "book.pdf.pages.json").write_text(
        json.dumps({"page_ids": ["r000p0", "r001p0"], "pages": 2}))
    assert vtb.load_page_map(str(pdf)) == ["r000p0", "r001p0"]


def test_page_map_found_beside_the_pdf_as_book_pages_json(vtb, tmp_path):
    pdf = tmp_path / "book.pdf"
    (tmp_path / "book.pages.json").write_text(
        json.dumps({"page_ids": ["r000p0", "r001p0"], "pages": 2}))
    assert vtb.load_page_map(str(pdf)) == ["r000p0", "r001p0"]


def test_page_map_is_none_when_no_sidecar_exists(vtb, tmp_path):
    assert vtb.load_page_map(str(tmp_path / "book.pdf")) is None


def test_page_map_is_none_rather_than_an_error_when_the_sidecar_is_unusable(
        vtb, tmp_path):
    # A broken sidecar must degrade to selecting by position, not crash.
    (tmp_path / "torn.pdf.pages.json").write_text("{not json at all")
    assert vtb.load_page_map(str(tmp_path / "torn.pdf")) is None

    (tmp_path / "wrong.pdf.pages.json").write_text(json.dumps({"pages": 4}))
    assert vtb.load_page_map(str(tmp_path / "wrong.pdf")) is None

    (tmp_path / "empty.pdf.pages.json").write_text(json.dumps({"page_ids": []}))
    assert vtb.load_page_map(str(tmp_path / "empty.pdf")) is None


def test_page_map_ids_come_back_as_strings(vtb, tmp_path):
    # Selectors arrive as text, so ids written as numbers must still match.
    (tmp_path / "book.pdf.pages.json").write_text(
        json.dumps({"page_ids": [1, 2], "pages": 2}))
    ids = vtb.load_page_map(str(tmp_path / "book.pdf"))
    assert ids == ["1", "2"]


def test_dropping_by_id_and_by_position_give_the_same_book(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(5)
    ids = [vtb.page_id(i, 0) for i in range(5)]

    by_position = finish(vtb, fake_img2pdf, paths, tmp_path,
                         drop_pages=["1", "3"], page_ids=ids)
    by_id = finish(vtb, fake_img2pdf, paths, tmp_path,
                   drop_pages=["r001p0", "r003p0"], page_ids=ids)

    assert by_position == by_id == [paths[0], paths[2], paths[4]]


def test_pdf_is_written_from_the_pages_that_survived(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(4)
    kept = finish(vtb, fake_img2pdf, paths, tmp_path, drop_pages=["0"])
    assert kept == paths[1:]
    assert (tmp_path / "book.pdf").read_bytes() == b"%PDF-1.4 fake"


def test_ids_and_positions_mix_freely_in_one_drop_list(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(5)
    ids = ["IMG_4471p0", "IMG_4471p1", "IMG_4472p0", "IMG_4473p0", "IMG_4474p0"]

    kept = finish(vtb, fake_img2pdf, paths, tmp_path,
                  drop_pages=["0", "IMG_4472p0", "4"], page_ids=ids)

    assert named(kept, paths, ids) == ["IMG_4471p1", "IMG_4473p0"]


def test_curated_drop_list_still_removes_the_right_pages_after_reextraction(
        vtb, fake_img2pdf, page_files, tmp_path):
    curated = ["r002p0", "r003p0"]

    first_paths = page_files(4)
    first_ids = ["r000p0", "r001p0", "r002p0", "r003p0"]
    again_paths = page_files(5)
    again_ids = ["r000p0", "r001p0", "r001p1", "r002p0", "r003p0"]

    kept_first = finish(vtb, fake_img2pdf, first_paths, tmp_path,
                        drop_pages=curated, page_ids=first_ids)
    kept_again = finish(vtb, fake_img2pdf, again_paths, tmp_path,
                        drop_pages=curated, page_ids=again_ids)

    assert named(kept_first, first_paths, first_ids) == ["r000p0", "r001p0"]
    assert named(kept_again, again_paths, again_ids) == \
        ["r000p0", "r001p0", "r001p1"]

    by_number = finish(vtb, fake_img2pdf, again_paths, tmp_path,
                       drop_pages=["2", "3"], page_ids=again_ids)
    assert named(by_number, again_paths, again_ids) == \
        ["r000p0", "r001p0", "r003p0"]


def test_swapping_by_id_and_by_position_give_the_same_book(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(4)
    ids = [vtb.page_id(i, 0) for i in range(4)]

    by_position = finish(vtb, fake_img2pdf, paths, tmp_path,
                         swap_pairs=[("1", "2")], page_ids=ids)
    by_id = finish(vtb, fake_img2pdf, paths, tmp_path,
                   swap_pairs=[("r001p0", "r002p0")], page_ids=ids)

    assert by_position == by_id == [paths[0], paths[2], paths[1], paths[3]]


def test_swap_names_pages_as_they_went_in_so_a_drop_cannot_renumber_it(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(6)

    got = finish(vtb, fake_img2pdf, paths, tmp_path,
                 drop_pages=["0"], swap_pairs=[("3", "4")])

    # Swap first, then drop, in the original numbering: the same book.
    swapped_then_dropped = [paths[1], paths[2], paths[4], paths[3], paths[5]]
    assert got == swapped_then_dropped
    assert got != [paths[1], paths[2], paths[3], paths[5], paths[4]]


def test_drop_and_swap_compose_the_same_in_either_order(
        vtb, fake_img2pdf, page_files, tmp_path):
    # The dropped page sits between the swapped pair, so both partners are tracked by original index.
    paths = page_files(6)

    got = finish(vtb, fake_img2pdf, paths, tmp_path,
                 drop_pages=["2"], swap_pairs=[("1", "4")])

    swap_first = [paths[0], paths[4], paths[2], paths[3], paths[1], paths[5]]
    then_drop = [p for p in swap_first if p != paths[2]]
    assert got == then_drop == [paths[0], paths[4], paths[3], paths[1], paths[5]]


def test_swap_skipped_when_partner_dropped(
        vtb, fake_img2pdf, page_files, tmp_path, capsys):
    paths = page_files(5)
    ids = [vtb.page_id(i, 0) for i in range(5)]

    got = finish(vtb, fake_img2pdf, paths, tmp_path,
                 drop_pages=["r002p0"], swap_pairs=[("r002p0", "r003p0")],
                 page_ids=ids)
    out = capsys.readouterr().out

    assert got == [paths[0], paths[1], paths[3], paths[4]]
    assert "skipped" in out and "already dropped" in out
    assert "r002p0" in out
    assert "Swapped 0 page pair(s)" in out


def test_swap_skipped_when_the_second_partner_was_dropped(
        vtb, fake_img2pdf, page_files, tmp_path, capsys):
    paths = page_files(5)

    got = finish(vtb, fake_img2pdf, paths, tmp_path,
                 drop_pages=["3"], swap_pairs=[("2", "3")])
    out = capsys.readouterr().out

    assert got == [paths[0], paths[1], paths[2], paths[4]]
    assert "skipped" in out and "already dropped" in out


def test_a_skipped_swap_does_not_abandon_the_rest_of_the_list(
        vtb, fake_img2pdf, page_files, tmp_path, capsys):
    paths = page_files(5)

    got = finish(vtb, fake_img2pdf, paths, tmp_path,
                 drop_pages=["2"], swap_pairs=[("2", "3"), ("0", "1")])
    out = capsys.readouterr().out

    assert got == [paths[1], paths[0], paths[3], paths[4]]
    assert "Swapped 1 page pair(s)" in out


def test_a_second_swap_sees_where_the_first_one_moved_the_page(
        vtb, fake_img2pdf, page_files, tmp_path):
    # Swaps chain: the second pair acts on where page 0 is now.
    paths = page_files(3)

    got = finish(vtb, fake_img2pdf, paths, tmp_path,
                 swap_pairs=[("0", "1"), ("0", "2")])

    assert got == [paths[1], paths[2], paths[0]]


def test_swaps_and_drops_together_keep_every_other_page_in_place(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(6)
    ids = ["r000p0", "r001p0", "r001p1", "r002p0", "r003p0", "IMG_9p0"]

    got = finish(vtb, fake_img2pdf, paths, tmp_path,
                 drop_pages=["r001p1"], swap_pairs=[("r002p0", "r003p0")],
                 page_ids=ids)

    assert named(got, paths, ids) == \
        ["r000p0", "r001p0", "r003p0", "r002p0", "IMG_9p0"]


def test_unknown_id_in_a_drop_list_stops_the_run(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(3)
    ids = [vtb.page_id(i, 0) for i in range(3)]

    with pytest.raises(SystemExit) as exc:
        finish(vtb, fake_img2pdf, paths, tmp_path,
               drop_pages=["r099p0"], page_ids=ids)

    assert "--drop-pages" in str(exc.value)
    assert "no page r099p0" in str(exc.value)


def test_unknown_id_in_a_swap_stops_the_run(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(3)
    ids = [vtb.page_id(i, 0) for i in range(3)]

    with pytest.raises(SystemExit) as exc:
        finish(vtb, fake_img2pdf, paths, tmp_path,
               swap_pairs=[("r000p0", "r099p0")], page_ids=ids)

    assert "--swap" in str(exc.value)
    assert "no page r099p0" in str(exc.value)


def test_an_id_with_no_page_map_stops_the_run_rather_than_guessing(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(3)

    with pytest.raises(SystemExit) as exc:
        finish(vtb, fake_img2pdf, paths, tmp_path, drop_pages=["r001p0"])

    assert "no page map is available" in str(exc.value)
    assert "--page-map" in str(exc.value)


def test_a_position_past_the_end_of_the_book_stops_the_run(
        vtb, fake_img2pdf, page_files, tmp_path):
    paths = page_files(5)

    with pytest.raises(SystemExit) as exc:
        finish(vtb, fake_img2pdf, paths, tmp_path, drop_pages=["99"])

    assert "outside this book (0-4)" in str(exc.value)


def test_single_small_illustration_does_not_become_the_page(vtb, tmp_path):
    import os
    src = "/Users/Bennett1/claude_knowledge/assets/books/FM4-25x11.pdf"
    if not os.path.exists(src):
        import pytest
        pytest.skip("fixture book not present")
    from PIL import Image
    paths = vtb.load_pages_from_pdf(src, str(tmp_path))
    with Image.open(paths[25]) as im:
        w, h = im.size
    # rendered whole page (~1600px wide at 300dpi), not the 616px illustration
    assert w > 1200, (w, h)
