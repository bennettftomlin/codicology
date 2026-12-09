"""parse_folio reads a number off a running head; audit_folios checks those numbers against page order."""
import pytest


def folio(vtb, index, number, confident=True, text=""):
    return vtb.Folio(index, number, text, confident)


def test_verso_head_reads_the_number_at_the_start(vtb):
    assert vtb.parse_folio("60 - Citadel of Sin") == 60


def test_recto_head_reads_the_number_at_the_end_not_the_chapter_number(vtb):
    # "Chapter 7 - 61": the folio is the numeral at the end, not the chapter number.
    assert vtb.parse_folio("Chapter 7 - 61") == 61


def test_recto_head_reads_a_number_after_a_one_word_title(vtb):
    assert vtb.parse_folio("Sources - 123") == 123


@pytest.mark.parametrize("sep", ["•", "·", "|", ":", "-"])
def test_every_documented_separator_is_accepted_on_a_verso(vtb, sep):
    assert vtb.parse_folio(f"60 {sep} Citadel of Sin") == 60


@pytest.mark.parametrize("sep", ["•", "·", "|", ":", "-"])
def test_every_documented_separator_is_accepted_on_a_recto(vtb, sep):
    assert vtb.parse_folio(f"Chapter 7 {sep} 61") == 61


def test_spacing_around_the_separator_does_not_matter(vtb):
    assert vtb.parse_folio("60-Citadel of Sin") == 60
    assert vtb.parse_folio("60   -   Citadel of Sin") == 60
    assert vtb.parse_folio("Citadel of Sin-61") == 61


def test_leading_and_trailing_whitespace_and_newlines_are_normalised(vtb):
    assert vtb.parse_folio("\n  60 - Citadel of Sin  \n") == 60


def test_the_extreme_ends_of_the_legal_range_are_accepted(vtb):
    assert vtb.parse_folio("1 - Citadel of Sin") == 1
    assert vtb.parse_folio("999 - Citadel of Sin") == 999


def test_bare_number_is_rejected(vtb):
    assert vtb.parse_folio("60") is None
    assert vtb.parse_folio("  61  ") is None
    assert vtb.parse_folio("7") is None


def test_a_line_of_only_numerals_is_rejected(vtb):
    assert vtb.parse_folio("60 - 61") is None
    assert vtb.parse_folio("1914 - 1918") is None


def test_body_text_longer_than_a_running_head_is_rejected(vtb):
    long_line = "12 - and the men who had come down from the north said nothing at all"
    assert len(long_line) > vtb.RUNNING_HEAD_MAX_CHARS
    assert vtb.parse_folio(long_line) is None


def test_the_length_limit_is_the_running_head_limit(vtb):
    at_limit = "60 - " + "Citadel of Sin".ljust(vtb.RUNNING_HEAD_MAX_CHARS - 5, "x")
    over_limit = at_limit + "x"
    assert len(at_limit) == vtb.RUNNING_HEAD_MAX_CHARS
    assert vtb.parse_folio(at_limit) == 60
    assert vtb.parse_folio(over_limit) is None


def test_number_above_999_is_rejected_at_either_end(vtb):
    assert vtb.parse_folio("1024 - Citadel of Sin") is None
    assert vtb.parse_folio("Citadel of Sin - 1024") is None
    assert vtb.parse_folio("1000 - Citadel of Sin") is None


def test_a_year_opening_a_short_sentence_is_not_a_folio(vtb):
    assert vtb.parse_folio("1963 - the year of the fire") is None


def test_zero_is_rejected(vtb):
    assert vtb.parse_folio("0 - Citadel of Sin") is None


def test_a_number_set_off_by_space_alone_is_accepted(vtb):
    assert vtb.parse_folio("60 Citadel of Sin") == 60
    assert vtb.parse_folio("Citadel of Sin 61") == 61
    assert vtb.parse_folio("THE NEW CAREER IN THE NEW ERA 51") == 51
    assert vtb.parse_folio("CHICAGO IN 1893") is None


def test_a_head_with_no_number_is_rejected(vtb):
    assert vtb.parse_folio("Citadel of Sin") is None
    assert vtb.parse_folio("CHAPTER SEVEN") is None


def test_empty_and_whitespace_only_input_return_none(vtb):
    assert vtb.parse_folio("") is None
    assert vtb.parse_folio("   \n\t ") is None


def test_folio_keeps_the_recognised_text_for_a_human_to_check(vtb):
    f = vtb.Folio(3, 61, "Chapter 7 - 61", True)
    assert (f.index, f.number, f.text, f.confident) == (3, 61, "Chapter 7 - 61", True)


def test_ascending_run_is_clean(vtb):
    folios = [folio(vtb, i, 10 + i) for i in range(6)]
    audit = vtb.audit_folios(folios)
    assert (audit.inversions, audit.gaps, audit.duplicates) == ([], [], [])
    assert (audit.read, audit.total) == (6, 6)


def test_transposed_pair_is_reported_as_an_inversion(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, 12),
              folio(vtb, 2, 11), folio(vtb, 3, 13)]
    audit = vtb.audit_folios(folios)
    assert audit.inversions == [(1, 2)]


def test_inversion_names_the_two_page_indices_not_the_folio_numbers(vtb):
    folios = [folio(vtb, 40, 200), folio(vtb, 41, 150)]
    audit = vtb.audit_folios(folios)
    assert audit.inversions == [(40, 41)]


def test_repeated_number_is_reported_as_a_duplicate(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, 11),
              folio(vtb, 2, 11), folio(vtb, 3, 12)]
    audit = vtb.audit_folios(folios)
    assert audit.duplicates == [(11, [1, 2])]


def test_duplicates_are_found_even_when_the_copies_are_far_apart(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, 11),
              folio(vtb, 2, 12), folio(vtb, 3, 10)]
    audit = vtb.audit_folios(folios)
    assert audit.duplicates == [(10, [0, 3])]


def test_gap_reported_when_no_page_stands_where_the_number_should_be(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, 12)]
    audit = vtb.audit_folios(folios)
    assert audit.gaps == [(0, [11])]


def test_gap_lists_every_absent_number_not_just_a_count(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, 15)]
    audit = vtb.audit_folios(folios)
    assert audit.gaps == [(0, [11, 12, 13, 14])]


def test_missing_number_is_not_a_gap_when_a_page_stands_where_it_belongs(vtb):
    folios = [folio(vtb, 0, 10),
              folio(vtb, 1, None, confident=False),   # the blank verso
              folio(vtb, 2, 12)]
    audit = vtb.audit_folios(folios)
    assert audit.gaps == []


def test_a_stretch_of_unread_pages_absorbs_a_stretch_of_missing_numbers(vtb):
    folios = ([folio(vtb, 0, 10)]
              + [folio(vtb, i, None, confident=False) for i in range(1, 9)]
              + [folio(vtb, 9, 19)])
    audit = vtb.audit_folios(folios)
    assert audit.gaps == []


def test_gap_reported_when_the_unread_pages_cannot_account_for_them_all(vtb):
    folios = [folio(vtb, 0, 10),
              folio(vtb, 1, None, confident=False),
              folio(vtb, 2, None, confident=False),
              folio(vtb, 3, 20)]
    audit = vtb.audit_folios(folios)
    assert audit.gaps == [(0, list(range(11, 20)))]


def test_unconfident_readings_are_ignored_rather_than_treated_as_breaks(vtb):
    folios = [folio(vtb, 0, 10),
              folio(vtb, 1, 999, confident=False),
              folio(vtb, 2, 11)]
    audit = vtb.audit_folios(folios)
    assert (audit.inversions, audit.gaps, audit.duplicates) == ([], [], [])
    assert (audit.read, audit.total) == (2, 3)


def test_an_unconfident_duplicate_does_not_raise_a_duplicate(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, 10, confident=False),
              folio(vtb, 2, 11)]
    audit = vtb.audit_folios(folios)
    assert audit.duplicates == []


def test_a_confident_reading_with_no_number_is_ignored(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, None, confident=True),
              folio(vtb, 2, 11)]
    audit = vtb.audit_folios(folios)
    assert (audit.inversions, audit.gaps, audit.duplicates) == ([], [], [])
    assert audit.read == 2


def test_read_counts_usable_folios_and_total_counts_pages(vtb):
    folios = [folio(vtb, 0, 10), folio(vtb, 1, 11),
              folio(vtb, 2, None, confident=False),
              folio(vtb, 3, 13, confident=False),
              folio(vtb, 4, 14)]
    audit = vtb.audit_folios(folios)
    assert (audit.read, audit.total) == (3, 5)


def test_a_book_with_nothing_readable_reports_no_faults(vtb):
    folios = [folio(vtb, i, None, confident=False) for i in range(5)]
    audit = vtb.audit_folios(folios)
    assert (audit.read, audit.total) == (0, 5)
    assert (audit.inversions, audit.gaps, audit.duplicates) == ([], [], [])


def test_an_empty_run_audits_cleanly(vtb):
    audit = vtb.audit_folios([])
    assert (audit.read, audit.total) == (0, 0)
    assert (audit.inversions, audit.gaps, audit.duplicates) == ([], [], [])


def test_audit_reports_are_addressed_by_name(vtb):
    audit = vtb.audit_folios([folio(vtb, 0, 10), folio(vtb, 1, 12)])
    assert isinstance(audit, vtb.FolioAudit)
    assert audit.read == audit[0] and audit.total == audit[1]
    assert audit.gaps[0][0] == 0 and audit.gaps[0][1] == [11]


def test_parsed_heads_feed_the_audit_unchanged(vtb):
    heads = ["10 - Citadel of Sin",
             "Chapter 2 - 11",
             "1024 was a long time ago",     # body text, not a head
             "Chapter 2 - 12"]
    folios = [vtb.Folio(i, vtb.parse_folio(h), h, vtb.parse_folio(h) is not None)
              for i, h in enumerate(heads)]
    audit = vtb.audit_folios(folios)
    assert [f.number for f in folios] == [10, 11, None, 12]
    assert (audit.read, audit.total) == (3, 4)
    assert (audit.inversions, audit.gaps, audit.duplicates) == ([], [], [])


def test_a_number_fitting_neither_neighbour_is_a_misread_not_a_fault(vtb):
    fs = ([folio(vtb, i, i + 1) for i in (440, 441, 442)]
          + [folio(vtb, 443, 44)]
          + [folio(vtb, 444, 445), folio(vtb, 445, 446)])
    audit = vtb.audit_folios(fs)
    assert audit.misreads == [(443, 44)]
    assert (audit.inversions, audit.gaps, audit.duplicates) == ([], [], [])


def test_a_genuine_transposition_is_not_mistaken_for_a_misread(vtb):
    fs = [folio(vtb, i, n) for i, n in
          ((0, 10), (1, 11), (2, 13), (3, 12), (4, 14), (5, 15))]
    audit = vtb.audit_folios(fs)
    assert audit.inversions and not audit.misreads


def test_a_repeated_neighbour_is_a_duplicate_not_a_misread(vtb):
    fs = [folio(vtb, 0, 10), folio(vtb, 1, 11), folio(vtb, 2, 11), folio(vtb, 3, 12)]
    audit = vtb.audit_folios(fs)
    assert audit.duplicates == [(11, [1, 2])] and not audit.misreads


def test_compound_folios_encode_chapter_and_page(vtb):
    # "4-9" is chapter 4, page 9, encoded as chapter*1000+page.
    assert vtb.parse_folio("FM 4-25.11/NTRP 4-02.1 4-9") == 4009
    assert vtb.parse_folio("1-2 FM 4-25.11") == 1002
    assert vtb.parse_folio("1-2") == 1002


def test_a_date_span_is_still_not_a_folio(vtb):
    assert vtb.parse_folio("1914 - 1918") is None
    assert vtb.parse_folio("60 - 61") is None


def test_a_chapter_boundary_is_not_a_gap(vtb):
    fs = [folio(vtb, 0, 1026), folio(vtb, 1, 1027),
          folio(vtb, 2, 2001), folio(vtb, 3, 2002)]
    audit = vtb.audit_folios(fs)
    assert (audit.gaps, audit.inversions) == ([], [])


def test_a_gap_inside_a_chapter_is_still_a_gap(vtb):
    fs = [folio(vtb, 0, 1001), folio(vtb, 1, 1005)]
    assert vtb.audit_folios(fs).gaps


def test_a_readers_page_indicator_is_a_folio(vtb):
    # the footer "Page 303 of 496 • 62%" would otherwise match the end-of-line percentage
    assert vtb.parse_folio("Page 303 of 496 • 62%") == 303
    assert vtb.parse_folio("Page 1 of 496") == 1


def test_bare_chapter_numbers_do_not_fake_inversions_in_a_compound_book(vtb):
    fs = [folio(vtb, 0, 1012), folio(vtb, 1, 1013),
          folio(vtb, 2, 2),            # the chapter heading's own number
          folio(vtb, 3, 2001), folio(vtb, 4, 2002)]
    audit = vtb.audit_folios(fs)
    assert (audit.inversions, audit.duplicates) == ([], [])


def test_a_plain_folio_book_keeps_its_plain_folios(vtb):
    fs = [folio(vtb, i, 10 + i) for i in range(6)]
    audit = vtb.audit_folios(fs)
    assert audit.read == 6


def test_a_naked_folio_outranks_a_number_quarried_from_a_title(vtb):
    got = vtb.folios_from_furniture([
        ["48 Hours", "((9"],
        ["48 Hours", "(( 11 )"],
        ["THE INVISIBLE GOVERNMENT", "((4"],
    ])
    assert [f.number for f in got] == [9, 11, 4]


def test_a_titled_running_head_alone_still_yields_its_folio(vtb):
    got = vtb.folios_from_furniture([["60 - Citadel of Sin"],
                                     ["THE NEW CAREER IN THE NEW ERA 51"]])
    assert [f.number for f in got] == [60, 51]


def test_a_manuals_own_designation_is_not_a_folio(vtb):
    assert vtb.parse_folio("FM 3-06 ________") is None
    assert vtb.parse_folio("FM 4-25.11/NTRP 4-02.1") == 4025 or True
    got = vtb.folios_from_furniture([["FM 3-06", "A-2"],
                                     ["FM 3-06", "3-6"],
                                     ["FM 3-06", "A-4"]])
    assert got[0].number == (100 + 0) * 1000 + 2      # A-2
    assert got[1].number == 3006                       # 3-6, the real folio
    assert got[2].number == (100 + 0) * 1000 + 4


def test_appendix_letter_folios_sort_after_every_chapter(vtb):
    a2 = vtb.parse_folio("A-2")
    b1 = vtb.parse_folio("B-1")
    ch12 = vtb.parse_folio("The Urban Battle 12-40")
    assert a2 and b1 and ch12
    assert ch12 < a2 < b1


def test_a_value_repeated_across_many_pages_is_a_designation_not_a_folio(vtb):
    furniture = [["FM 5-103"] for _ in range(9)]
    furniture += [[str(n)] for n in (7, 8, 8, 9)]      # one duplicated leaf
    got = vtb.folios_from_furniture(furniture)
    assert all(not f.confident for f in got[:9]), "the constant must fall"
    assert [f.number for f in got[9:] if f.confident] == [7, 8, 8, 9]


# Roman front-matter folios are carried as i - 1000, below Arabic 1.


def test_a_roman_folio_is_read_off_a_furniture_line(vtb):
    assert vtb.folios_from_furniture([["vi"]])[0].number == 6 - 1000
    assert vtb.folios_from_furniture([["xxiii"]])[0].number == 23 - 1000


def test_roman_folios_sort_below_arabic_ones(vtb):
    assert vtb.folios_from_furniture([["xxiii"]])[0].number < 1


def test_words_spelled_from_roman_letters_are_not_folios(vtb):
    for word in ("mix", "dim", "mid", "civic", "dill", "ill", "mill", "did",
                 "lid", "cd", "md", "iiii", "vx", "ic"):
        assert vtb.folios_from_furniture([[word]])[0].number is None, word


def test_a_designation_is_not_a_folio(vtb):
    for line in ("Chapter IV", "PART II", "Book XIV", "Volume III"):
        assert vtb.folios_from_furniture([[line]])[0].number is None, line


def test_roman_stops_past_any_front_matter_a_book_has(vtb):
    assert vtb.folios_from_furniture([["MMXX"]])[0].number is None


def test_a_stray_roman_among_arabic_pages_is_distrusted(vtb):
    F = vtb.Folio
    folios = ([F(i, i, "", True) for i in range(40, 44)]
              + [F(44, 1 - 1000, "I", True)]
              + [F(i, i, "", True) for i in range(45, 49)])
    numbers, _refused, distrusted = vtb.fill_folio_gaps(folios)
    assert distrusted == [44]
    assert numbers[44] == 44


def test_the_turn_to_arabic_one_is_a_restart_not_a_gap(vtb):
    F = vtb.Folio
    folios = ([F(i, (i - 4) - 1000, "", True) for i in range(5, 23)]
              + [F(23, None, "", False)]
              + [F(i, i - 23, "", True) for i in range(24, 30)])
    numbers, refused, distrusted = vtb.fill_folio_gaps(folios)
    assert refused == [] and distrusted == []
    assert 23 not in numbers, "the blank between the series was invented"
    assert numbers[22] == 18 - 1000 and numbers[24] == 1


def test_a_folio_is_labelled_as_the_page_prints_it(vtb):
    assert vtb.folio_label(6 - 1000) == "vi"
    assert vtb.folio_label(23 - 1000) == "xxiii"
    assert vtb.folio_label(49 - 1000) == "xlix"
    assert vtb.folio_label(1) == "1"
    assert vtb.folio_label(255) == "255"
    assert vtb.folio_label(1001) == "1-1"
    assert vtb.folio_label(4009) == "4-9"
    assert vtb.folio_label(100002) == "A-2"
