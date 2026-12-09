"""Running heads the layout pass called content, found by the book printing the same line elsewhere as furniture."""
import pytest


def census(shape_counts):
    """page_furniture as read_pages builds it: the text of each page's heads."""
    pages = []
    for text, n in shape_counts.items():
        pages.extend([[text.format(i)] for i in range(1, n + 1)])
    return pages


def test_a_head_the_layout_called_a_heading_goes_when_the_book_prints_it_elsewhere(vtb):
    bodies = ["<h2>10 THE REBEL PASSION</h2><p>Mass and sometimes in the very "
              "early morning when the birds sing.</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"{0} THE REBEL PASSION": 9}))

    assert removed == [(0, "10 THE REBEL PASSION")]
    assert bodies == ["<p>Mass and sometimes in the very early morning when "
                      "the birds sing.</p>"]


def test_the_sentence_the_head_interrupted_survives_it_untouched(vtb):
    prose = ("<p>go into a convent, neither allow any man&#8217;s hand to come "
             "upon her.</p><p>So my father sent me to Glastonbury.</p>")
    bodies = ["<h2>12 THE REBEL PASSION</h2>" + prose]
    vtb.strip_missed_running_heads(bodies, census({"{0} THE REBEL PASSION": 9}))
    assert bodies[0] == prose


def test_a_running_foot_at_the_far_end_of_the_page_goes_the_same_way(vtb):
    bodies = ["<p>the text of the page</p><p>Saylor.org 872</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"Saylor.org {0}00": 4}))
    assert removed == [(0, "Saylor.org 872")]
    assert bodies == ["<p>the text of the page</p>"]


def test_a_page_carrying_a_head_and_a_foot_loses_both(vtb):
    bodies = ["<h3>46 THE REBEL PASSION</h3><p>prose</p><p>Saylor.org 46</p>"]
    removed = vtb.strip_missed_running_heads(
        bodies, census({"{0} THE REBEL PASSION": 5, "Saylor.org {0}": 5}))
    assert [t for _, t in removed] == ["46 THE REBEL PASSION", "Saylor.org 46"]
    assert bodies == ["<p>prose</p>"]


def both_dresses(n=9):
    """A book numbers versos at the front of the head and rectos at the back."""
    return ([[f"{2 * k} THE REBEL PASSION"] for k in range(5, 5 + n)]
            + [[f"THE REBEL PASSION {2 * k + 1}"] for k in range(5, 5 + n)])


def test_a_head_fused_to_the_paragraph_it_interrupts_is_still_found(vtb):
    bodies = ["<p>34 THE REBEL PASSION<br/>cruelly ill-used her. "
              "His strength was whole.</p>"]
    removed = vtb.strip_missed_running_heads(bodies, both_dresses())
    assert removed == [(0, "34 THE REBEL PASSION")]
    assert bodies == ["<p>cruelly ill-used her. His strength was whole.</p>"]


def test_the_other_dress_of_the_same_head_too(vtb):
    bodies = ["<p>THE REBEL PASSION 29<br/>whole arch as it had been.</p>"]
    removed = vtb.strip_missed_running_heads(bodies, both_dresses())
    assert removed == [(0, "THE REBEL PASSION 29")]
    assert bodies == ["<p>whole arch as it had been.</p>"]


def test_a_fused_foot_at_the_end_of_the_page_goes_as_well(vtb):
    bodies = ["<p>prose that ends the page<br/>52 THE REBEL PASSION</p>"]
    removed = vtb.strip_missed_running_heads(bodies, both_dresses())
    assert removed == [(0, "52 THE REBEL PASSION")]
    assert bodies == ["<p>prose that ends the page</p>"]


def test_a_line_break_in_ordinary_prose_is_not_a_head(vtb):
    bodies = ["<p>ordinary prose<br/>with a line break and no head at all</p>"]
    assert vtb.strip_missed_running_heads(bodies, both_dresses()) == []


def test_a_fused_line_the_book_never_prints_as_furniture_stays(vtb):
    bodies = ["<p>34 SOME OTHER TITLE<br/>and the prose beneath it.</p>"]
    assert vtb.strip_missed_running_heads(bodies, both_dresses()) == []


def test_the_fused_head_is_judged_on_its_own_text_not_the_block(vtb):
    prose = ("cruelly ill-used her. " * 12).strip()
    bodies = [f"<p>34 THE REBEL PASSION<br/>{prose}</p>"]
    assert len(vtb._strip_tags(bodies[0])) > vtb.RUNNING_HEAD_MAX_CHARS * 3
    removed = vtb.strip_missed_running_heads(bodies, both_dresses())
    assert removed == [(0, "34 THE REBEL PASSION")]
    assert bodies == [f"<p>{prose}</p>"]


def test_two_furniture_sightings_are_a_coincidence_and_the_line_stays(vtb):
    bodies = ["<h2>10 THE REBEL PASSION</h2><p>prose</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"{0} THE REBEL PASSION": 2}))
    assert removed == []
    assert bodies == ["<h2>10 THE REBEL PASSION</h2><p>prose</p>"]


def test_a_book_whose_layout_pass_found_no_furniture_at_all_is_left_alone(vtb):
    bodies = ["<h2>10 THE REBEL PASSION</h2><p>prose</p>"]
    assert vtb.strip_missed_running_heads(bodies, [[], [], []]) == []
    assert bodies == ["<h2>10 THE REBEL PASSION</h2><p>prose</p>"]


def test_a_bare_chapter_number_over_its_title_is_not_a_folio_and_stays(vtb):
    bodies = ["<h1>3</h1><h2>The Rise of the Third Estate</h2><p>prose</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"{0}": 40}))
    assert removed == []
    assert bodies[0].startswith("<h1>3</h1>")


def test_a_repeated_section_title_with_no_folio_in_it_stays(vtb):
    bodies = ["<h2>Working the Phones</h2><p>prose</p>"]
    removed = vtb.strip_missed_running_heads(
        bodies, [["Working the Phones"]] * 6)
    assert removed == []


def test_a_year_in_a_head_is_not_a_folio(vtb):
    bodies = ["<h2>The 2000s: acceleration renewed</h2><p>prose</p>"]
    removed = vtb.strip_missed_running_heads(
        bodies, [["The 2000s: acceleration renewed"]] * 5)
    assert removed == []


def test_a_chapter_number_above_the_chapters_name_is_an_opening_not_a_head(vtb):
    # parse_folio accepts 'Chapter 9', so only the heading beside it spares this page.
    assert vtb.parse_folio("Chapter 9") == 9
    bodies = ["<h2>Chapter 9</h2><h2>Direct Methods for Countering "
              "Insurgencies</h2><p>prose</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"Chapter {0}": 8}))
    assert removed == []


def test_the_same_line_over_prose_instead_of_a_title_is_furniture(vtb):
    bodies = ["<h2>Chapter 9</h2><p>the insurgency had by then split.</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"Chapter {0}": 8}))
    assert removed == [(0, "Chapter 9")]


def test_a_foot_directly_under_a_heading_is_spared_too(vtb):
    bodies = ["<p>prose</p><h2>A Closing Section</h2><p>Saylor.org 872</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"Saylor.org {0}": 5}))
    assert removed == []


def test_a_head_shaped_line_in_the_middle_of_the_page_is_not_touched(vtb):
    bodies = ["<p>opening prose</p><p>10 THE REBEL PASSION</p><p>closing</p>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"{0} THE REBEL PASSION": 9}))
    assert removed == []


def test_a_page_that_opens_with_a_figure_is_left_alone(vtb):
    bodies = ['<figure><img src="fig_0001.jpg"/><figcaption>10 THE REBEL '
              'PASSION</figcaption></figure><p>prose</p>']
    removed = vtb.strip_missed_running_heads(bodies, census({"{0} THE REBEL PASSION": 9}))
    assert removed == []
    assert "<figure>" in bodies[0]


def test_a_long_line_is_prose_however_often_the_shape_recurs(vtb):
    long = ("10 THE REBEL PASSION and a great deal more text besides, well "
            "past anything a running head would ever carry")
    bodies = [f"<p>{long}</p><p>more</p>"]
    removed = vtb.strip_missed_running_heads(
        bodies, census({"{0} THE REBEL PASSION": 9}))
    assert removed == []


def test_a_head_alone_on_an_otherwise_empty_leaf_is_left_where_it_is(vtb):
    # Emptying it would hand it to the blank pass, which deletes the page and its anchor.
    bodies = ["<h2>110 THE REBEL PASSION</h2>"]
    removed = vtb.strip_missed_running_heads(bodies, census({"{0} THE REBEL PASSION": 9}))
    assert removed == []
    assert bodies == ["<h2>110 THE REBEL PASSION</h2>"]


def test_a_head_on_a_page_that_is_otherwise_only_a_picture_still_goes(vtb):
    bodies = ['<h2>110 THE REBEL PASSION</h2><figure><img src="f.jpg"/></figure>']
    removed = vtb.strip_missed_running_heads(bodies, census({"{0} THE REBEL PASSION": 9}))
    assert removed == [(0, "110 THE REBEL PASSION")]
    assert bodies == ['<figure><img src="f.jpg"/></figure>']


def test_every_page_is_judged_on_the_whole_books_evidence_not_its_own(vtb):
    # The convicting furniture is on pages already walked past: the census covers the finished book.
    bodies = ["<h2>10 THE REBEL PASSION</h2><p>alpha</p>",
              "<p>beta</p>",
              "<p>gamma</p>"]
    furn = [[], ["12 THE REBEL PASSION"], ["14 THE REBEL PASSION"]]
    furn += [["16 THE REBEL PASSION"]]
    removed = vtb.strip_missed_running_heads(bodies, furn)
    assert removed == [(0, "10 THE REBEL PASSION")]


def _notes_pages(n=8):
    """The notes section: the opening page's heading, REFERENCES atop every recto, the title as furniture atop every verso, folios at the foot."""
    notes = "<ol><li>22. Data sourced from the IMF's outlook database.</li></ol>"
    bodies, furn = [], []
    for p in range(n):
        if p == 0:
            bodies.append("<h1>References</h1><p>All hyperlinks accessed "
                          "before December 31, 2019.</p>" + notes)
            furn.append(["201"])
        elif p % 2 == 0:
            bodies.append("<h2>REFERENCES</h2>" + notes)
            furn.append([str(201 + p)])
        else:
            bodies.append(notes)
            furn.append(["CHINA'S ENGINE OF ENVIRONMENTAL COLLAPSE",
                         str(201 + p)])
    return bodies, furn


def test_a_head_with_no_folio_goes_on_its_rhythm(vtb):
    bodies, furn = _notes_pages()
    removed = vtb.strip_missed_running_heads(bodies, furn)
    assert removed == [(2, "REFERENCES"), (4, "REFERENCES"), (6, "REFERENCES")]
    assert not any(b.startswith("<h2>REFERENCES") for b in bodies)


def test_the_first_page_of_the_run_is_the_sections_own_heading(vtb):
    # An opening page prints no running head, so the run's first sighting is the section's heading.
    bodies, furn = _notes_pages()
    vtb.strip_missed_running_heads(bodies, furn)
    assert bodies[0].startswith("<h1>References</h1>")


def test_a_verso_head_the_layout_calls_a_heading_once_goes_too(vtb):
    # Furniture on every other verso carries the rhythm for the one the layout called a heading.
    bodies, furn = _notes_pages()
    bodies[3] = ("<h2>CHINA'S ENGINE OF ENVIRONMENTAL COLLAPSE</h2>"
                 "<p>formula see the recall notice.</p>")
    furn[3] = ["204"]
    removed = vtb.strip_missed_running_heads(bodies, furn)
    assert (3, "CHINA'S ENGINE OF ENVIRONMENTAL COLLAPSE") in removed
    assert bodies[3] == "<p>formula see the recall notice.</p>"


def test_a_section_title_that_returns_once_a_chapter_stays(vtb):
    bodies = ["<p>prose</p>"] * 90
    for p in (10, 40, 70):
        bodies[p] = "<h2>Key Terms</h2><p>absolute advantage</p>"
    furn = [[str(p + 1)] for p in range(90)]
    assert vtb.strip_missed_running_heads(bodies, furn) == []


def test_an_opening_and_two_more_sightings_are_still_a_coincidence(vtb):
    # The run's first page is the heading itself, so the head must be seen three times besides it.
    bodies, furn = _notes_pages(6)          # References, then pages 2 and 4
    assert vtb.strip_missed_running_heads(bodies, furn) == []


def test_a_callout_under_the_pages_own_running_head_stays(vtb):
    # A page with its running head already in hand has no second one.
    bodies, furn = [], []
    for p in range(8):
        bodies.append("<h2>NOTE</h2><p>Do not remove the helmet.</p>"
                      if p % 2 else "<p>Check the airway first.</p>")
        furn.append(["FM 4-25.11/NTRP 4-02.1/AFMAN 44-163(I)", f"2-{p + 1}"])
    assert vtb.strip_missed_running_heads(bodies, furn) == []


def test_a_line_repeated_at_the_foot_of_the_page_stays(vtb):
    # The rhythm is read at the head only; the foot is where a page repeats its own apparatus.
    firsts = ["Coal led the mix.", "Oil followed it.", "Gas rose fastest.",
              "Hydro held steady.", "Wind barely showed.", "Solar was last."]
    bodies = [f"<p>{t}</p><p>Source: IEA Energy Balances</p>" for t in firsts]
    furn = [[str(70 + p)] for p in range(6)]
    assert vtb.strip_missed_running_heads(bodies, furn) == []


def _short_chapter(run_on=True):
    """Short chapters: the verso head, set as a heading, opens three pages in rhythm; two of them stand inside a sentence."""
    ends = ("which we shall call the", "self-replacing state.", "the products of")
    bodies, furn = ["<h1>CHAPTER II</h1><h2>Production with a Surplus</h2><p>Opens.</p>"], [["5"]]
    for k, end in enumerate(ends):
        bodies.append(f"<p>Prose of the recto, ending {end}</p>")
        furn.append([str(6 + 2 * k)])
        nxt = "products. Necessaries are basic." if run_on else "Necessaries are basic."
        bodies.append(f"<h2>PRODUCTION WITH A SURPLUS</h2><p>{nxt}</p>")
        furn.append([str(7 + 2 * k)])
    return bodies, furn


def test_a_head_inside_a_sentence_goes_though_seen_only_three_times(vtb):
    bodies, furn = _short_chapter()
    removed = vtb.strip_missed_running_heads(bodies, furn)
    # pages 2 and 6 stand inside a sentence; page 4 follows a full stop
    assert removed == [(2, "PRODUCTION WITH A SURPLUS"), (6, "PRODUCTION WITH A SURPLUS")]
    assert bodies[2] == "<p>products. Necessaries are basic.</p>"
    assert bodies[4].startswith("<h2>PRODUCTION WITH A SURPLUS</h2>")


def test_three_sightings_that_interrupt_nothing_stay(vtb):
    bodies, furn = _short_chapter(run_on=False)
    assert vtb.strip_missed_running_heads(bodies, furn) == []


def test_a_heading_after_an_unfinished_line_but_before_a_capital_stays(vtb):
    bodies, furn = _short_chapter()
    bodies[2] = "<h2>PRODUCTION WITH A SURPLUS</h2><p>Necessaries are basic.</p>"
    removed = vtb.strip_missed_running_heads(bodies, furn)
    assert (2, "PRODUCTION WITH A SURPLUS") not in removed


def test_a_page_that_ends_on_an_address_interrupts_nothing(vtb):
    """A web address ends the notes; the index then opens with "absence 21" in lower case under INDEX."""
    bodies, furn = _short_chapter()
    bodies[1] = "<p>See https://libcom.org/library/revolt-against-work</p>"
    bodies[2] = "<h2>PRODUCTION WITH A SURPLUS</h2><p>absence 21</p>"
    removed = vtb.strip_missed_running_heads(bodies, furn)
    assert (2, "PRODUCTION WITH A SURPLUS") not in removed
