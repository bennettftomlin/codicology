"""The contents parser noticing its own bad parse, and the margins' chapters merged in where it failed."""
import pytest


def _placed(vtb, rows):
    """rows: (title, target_page_or_None)"""
    return [(vtb.TocEntry(t, None, "", 2), pg, pg is not None)
            for t, pg in rows]


def _chapters(vtb, spans):
    return [vtb.Chapter(t, a, b) for t, a, b in spans]


def test_a_sparse_parse_announces_itself(vtb):
    placed = _placed(vtb, [(f"Entry {i}", i * 3) for i in range(7)])
    warns = vtb.contents_confidence(placed, 288, 0, 0)
    assert any("sparse" in w for w in warns), warns


def test_a_normal_parse_stays_quiet(vtb):
    placed = _placed(vtb, [(f"{i}. Chapter {i}", i * 8) for i in range(1, 13)])
    assert vtb.contents_confidence(placed, 300, 0, 0) == []


def test_widespread_placement_failure_announces_itself(vtb):
    placed = _placed(vtb, [(f"Entry {i}", None) for i in range(12)])
    warns = vtb.contents_confidence(placed, 300, 9, 0)
    assert any("never placed" in w for w in warns), warns


def test_a_gap_in_the_printed_chapter_numbers_announces_itself(vtb):
    placed = _placed(vtb, [("4 Case Studies of Media Content, 2011", 87),
                           ("5 Impacts of Media Coverage", 131)])
    warns = vtb.contents_confidence(placed, 60, 0, 0)
    assert any("never parsed" in w for w in warns), warns


def test_spelled_out_numbers_join_the_sequence(vtb):
    placed = _placed(vtb, [("CHAPTER ONE. Beginnings", 4),
                           ("CHAPTER TWO. The Middle", 30),
                           ("CHAPTER THREE. The End", 60)])
    assert vtb.contents_confidence(placed, 90, 0, 0) == []


def test_section_numbers_and_years_are_not_chapter_numbers(vtb):
    placed = _placed(vtb, [("2-15. Steel Helmet", 20),
                           ("8-4. Interrelationship", 40),
                           ("The Crisis, 1640–49", 60)])
    warns = vtb.contents_confidence(placed, 30, 0, 0)
    assert not any("never parsed" in w for w in warns), warns


def test_unmerged_disagreement_announces_itself(vtb):
    placed = _placed(vtb, [("Something", 5)])
    warns = vtb.contents_confidence(placed, 30, 0, 4)
    assert any("running heads describe 4" in w for w in warns), warns


def _pos_of(n):
    return {i: i for i in range(n)}


def test_a_plainly_failed_parse_gets_the_margins_chapters(vtb):
    placed = _placed(vtb, [("Acknowledgements", 3), ("Index", 280)])
    furn = _chapters(vtb, [("THE COLLAPSE", 10, 25), ("THE OTHER", 26, 44),
                           ("UPSIDE DOWN", 45, 60), ("THIRD ESTATE", 61, 80)])
    missing = vtb.furniture_absent_from_contents(placed, furn, _pos_of(300))
    assert len(missing) == 4
    merged, n = vtb.merge_missing_furniture(placed, missing, len(furn))
    assert n == 4
    targets = [t for _, t, _ in merged]
    assert targets == sorted(targets, key=lambda x: (x is None, x)), targets


def test_a_healthy_parse_is_left_entirely_alone(vtb):
    placed = _placed(vtb, [(f"CHAPTER {i}", i * 10) for i in range(1, 9)])
    furn = _chapters(vtb, [(f"TITLE {i}", i * 10, i * 10 + 9)
                           for i in range(1, 9)])
    missing = vtb.furniture_absent_from_contents(placed, furn, _pos_of(100))
    assert missing == []


def test_a_title_covered_chapter_is_not_duplicated(vtb):
    placed = _placed(vtb, [("The Collapse of the Middle Ages", 4)])
    furn = _chapters(vtb, [("THE COLLAPSE OF THE MIDDLE AGES", 10, 30)])
    assert vtb.furniture_absent_from_contents(placed, furn, _pos_of(50)) == []


def test_even_a_small_shortfall_is_made_good(vtb):
    placed = _placed(vtb, [(f"{i}. Chapter", i * 10) for i in range(1, 11)])
    furn = _chapters(vtb, [("A REAL DIVISION", 45, 52)])
    missing = vtb.furniture_absent_from_contents(placed, furn, _pos_of(120))
    merged, n = vtb.merge_missing_furniture(placed, missing, len(furn))
    assert n == 1
    assert any(e.title == "A REAL DIVISION" for e, _, _ in merged)


def test_a_bare_letter_head_is_not_a_nav_label(vtb):
    placed = _placed(vtb, [("Chapter One", 5)])
    furn = _chapters(vtb, [("A", 40, 47), ("B", 48, 55),
                           ("GLOSSARY", 56, 62)])
    missing = vtb.furniture_absent_from_contents(placed, furn, _pos_of(70))
    merged, n = vtb.merge_missing_furniture(placed, missing, len(furn))
    assert n == 1
    titles = [e.title for e, _, _ in merged]
    assert "GLOSSARY" in titles and "A" not in titles


def test_a_head_starting_after_a_verso_opening_is_covered(vtb):
    placed = _placed(vtb, [("1. The Chapter", 10)])
    furn = _chapters(vtb, [("THE CHAPTER HEAD TEXT DIFFERS", 12, 30)])
    assert vtb.furniture_absent_from_contents(placed, furn, _pos_of(40)) == []


def test_an_unplaced_leaf_does_not_cover_its_chapter(vtb):
    placed = [(vtb.TocEntry("The Gathering Storm", None, "", 2), None, False)]
    furn = _chapters(vtb, [("THE GATHERING STORM", 20, 34)])
    missing = vtb.furniture_absent_from_contents(placed, furn, _pos_of(40))
    assert len(missing) == 1


def test_an_unplaced_grouping_still_covers(vtb):
    placed = [(vtb.TocEntry("The Gathering Storm", None, "", 0), None, False)]
    furn = _chapters(vtb, [("THE GATHERING STORM", 20, 34)])
    assert vtb.furniture_absent_from_contents(placed, furn, _pos_of(40)) == []


def test_a_head_that_is_the_subtitle_covers_its_chapter(vtb):
    placed = _placed(
        vtb, [("CHAPTER ONE. “The King’s in His Castle”: "
               "The Collapse of the Middle Ages", 40)])
    furn = _chapters(vtb, [("THE COLLAPSE OF THE MIDDLE AGES", 90, 110)])
    assert vtb.furniture_absent_from_contents(placed, furn, _pos_of(120)) == []


def test_a_folio_less_contents_covers_through_its_hunted_targets(vtb):
    bodies = ["x"] * 60
    bodies[9] = "<h2>The Collapse of the Middle Ages</h2><p>ink</p>"
    placed = [(vtb.TocEntry("The Collapse of the Middle Ages", None, "", 2),
               None, False)]
    links, v, m, resolved = vtb.nav_from_placed(
        placed, {i: i for i in range(60)}, list(range(60)), bodies, set(),
        make_link=lambda h, t, u: (h, t), make_section=lambda t, h: (t, h))
    assert resolved[0][1] == 9, resolved
    furn = [vtb.Chapter("THE COLLAPSE OF THE MIDDLE AGES", 10, 30)]
    assert vtb.furniture_absent_from_contents(
        resolved, furn, {i: i for i in range(60)}) == []


def test_the_contents_page_is_not_a_chapter_of_the_book(vtb):
    for name in ("Contents", "CONTENTS",
                 "http://www.archive.org/details/tihkalcontinuati00shul"):
        assert vtb._NOT_A_CHAPTER_NAME.match(name), name
    assert not vtb._NOT_A_CHAPTER_NAME.match("Contents Under Pressure")


def test_a_located_chapter_resolves_its_own_entry_in_place(vtb):
    placed = [(vtb.TocEntry("3 Media Content: Press and TV Samples, 2006",
                            None, "", 1), None, False),
              (vtb.TocEntry("Introduction", None, "", 2), 4, True)]
    furn = _chapters(vtb, [("MEDIA CONTENT, 2", 60, 84)])
    missing = vtb.furniture_absent_from_contents(placed, furn, _pos_of(100))
    merged, n = vtb.merge_missing_furniture(placed, missing, 1)
    assert n == 1
    assert len(merged) == len(placed), "resolved in place, not inserted"
    e, t, _ = merged[0]
    assert e.title == "3 Media Content: Press and TV Samples, 2006"
    assert t == 60
    assert not any(e.title == "MEDIA CONTENT, 2" for e, _, _ in merged)
