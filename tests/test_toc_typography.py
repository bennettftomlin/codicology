"""Hierarchy a contents page declares by typography: bold chapters, indented subsections."""


def contents(rows, head=None):
    """A contents page as the recogniser hands it over: a table of rows,
    each a title cell and a folio cell."""
    out = [f"<h2>{head}</h2>"] if head else []
    out.append("<table>")
    for title, folio, bold, indent in rows:
        cell = f"<b>{title}</b>" if bold else title
        out.append(f"<tr><td>{' ' * indent}{cell}</td><td>{folio}</td></tr>")
    out.append("</table>")
    return ["<p>front matter</p>", "<h1>Contents</h1>" + "".join(out)]


def book_rows():
    return [("Introduction", 1, True, 0),
            ("Setting the Scene", 1, False, 4),
            ("Six Points", 5, False, 4),
            ("1 Currents of Queer", 9, True, 0),
            ("Community and Subversion", 9, False, 4),
            ("Phenomenally Queer", 16, False, 4),
            ("2 The Universal Alternative", 40, True, 0),
            ("Gay Politics in America", 41, False, 4),
            ("Wedded to Subversion", 52, False, 4)]


def test_bold_marks_the_chapter_and_plain_rows_nest_under_it(vtb):
    entries, _ = vtb.parse_printed_toc(contents(book_rows()))
    got = [(e.depth, e.title) for e in entries]
    assert (1, "Introduction") in got
    assert (1, "1 Currents of Queer") in got
    assert (2, "Phenomenally Queer") in got
    assert (1, "Phenomenally Queer") not in got


def test_indentation_speaks_when_nothing_is_bold(vtb):
    rows = [(t, f, False, i) for t, f, _, i in book_rows()]
    entries, _ = vtb.parse_printed_toc(contents(rows))
    depths = {e.title: e.depth for e in entries}
    assert depths["1 Currents of Queer"] == 1
    assert depths["Phenomenally Queer"] == 2


def test_a_uniformly_bold_contents_stays_flat(vtb):
    rows = [(t, f, True, 0) for t, f, _, i in book_rows()]
    entries, _ = vtb.parse_printed_toc(contents(rows))
    assert all(e.depth == 2 for e in entries)


def test_a_chapter_with_no_subsections_is_still_a_chapter(vtb):
    rows = book_rows() + [("3 A Chapter Alone", 60, True, 0)]
    entries, _ = vtb.parse_printed_toc(contents(rows))
    depths = {e.title: e.depth for e in entries}
    assert depths["3 A Chapter Alone"] == 1
    assert depths["Phenomenally Queer"] == 2, "its subsections still nest"

def test_the_book_reprinting_its_title_does_not_adopt_the_chapters(vtb):
    entries, _ = vtb.parse_printed_toc(
        contents(book_rows(), head="AFTER QUEER THEORY"),
        book_title="After Queer Theory")
    assert not any(e.title == "AFTER QUEER THEORY" for e in entries)


def test_a_division_that_names_no_division_is_still_a_grouping(vtb):
    half = book_rows()[:5], book_rows()[5:]
    page = (["<p>front</p>", "<h1>Contents</h1>"
             + "<h2>HOW THE NORTHWEST WAS LOST TO FRANCE</h2>"
             + contents(half[0])[1].split("</h1>", 1)[1]
             + "<h2>THE WINNING OF THE NORTHWEST</h2>"
             + contents(half[1])[1].split("</h1>", 1)[1]])
    entries, _ = vtb.parse_printed_toc(
        page, book_title="The Conquest of the Old Northwest")
    parts = [e for e in entries if e.title.startswith("HOW THE NORTHWEST")]
    assert parts and parts[0].depth == 0, [(e.depth, e.title) for e in entries]


def test_a_named_part_division_is_still_a_grouping(vtb):
    entries, _ = vtb.parse_printed_toc(
        contents(book_rows(), head="PART ONE: THE EARLY YEARS"),
        book_title="Some Other Book")
    parts = [e for e in entries if e.title.startswith("PART ONE")]
    assert parts and parts[0].depth == 0


def test_the_apparatus_is_not_a_subsection(vtb):
    rows = [("Acknowledgments", 7, False, 0),
            ("1 Introduction", 1, True, 0),
            ("2 Working in the Call Centre", 20, True, 0),
            ("3 Management", 40, True, 0),
            ("4 Moments of Resistance", 60, True, 0),
            ("5 Precarious Organisation", 80, True, 0),
            ("6 Conclusion", 100, True, 0),
            ("Notes", 110, False, 0),
            ("References", 120, False, 0),
            ("Index", 130, False, 0)]
    entries, _ = vtb.parse_printed_toc(contents(rows))
    assert all(e.depth == 2 for e in entries), \
        [(e.depth, e.title) for e in entries if e.depth < 2]


def test_back_matter_is_lifted_out_of_the_last_chapter(vtb):
    rows = book_rows() + [("Notes", 200, False, 0),
                          ("Index", 210, False, 0)]
    entries, _ = vtb.parse_printed_toc(contents(rows))
    depths = {e.title: e.depth for e in entries}
    assert depths["1 Currents of Queer"] == 1
    assert depths["Phenomenally Queer"] == 2, "real subsections still nest"
    # …and the book's own back matter is not one of that chapter's sections
    assert depths["Notes"] == 1 and depths["Index"] == 1


def _banner_page(rows):
    out = ["<table>"]
    for title, folio, indent in rows:
        cell = f"<td>{' ' * indent}{title}</td>"
        out.append(f"<tr>{cell}<td>{folio}</td></tr>" if folio
                   else f"<tr>{cell}<td/></tr>")
    out.append("</table>")
    return ["<h1>Contents</h1>" + "".join(out)]


def test_a_part_named_for_all_it_contains_is_still_a_part(vtb):
    page = _banner_page([
        ("Introduction", "1", 0),
        ("Part I: YUGOSLAVIA, GREECE, POLAND AND LATVIA – Between the blocs",
         "", 0),
        ("2. Yugoslavia – Balancing Powers", "25", 4),
        ("3. Greece – Allies at War with the Resistance", "38", 4),
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert any(t.startswith("Part I:") for t in titles)


def test_a_book_that_indents_its_banners_instead_still_gets_them(vtb):
    page = _banner_page([
        ("Part I. Poverty finance and the antinomies of colonialism", "", 11),
        ("1. A colonial problem", "23", 0),
        ("Part II. Making markets for poverty finance", "", 11),
        ("4. Commercialising community", "85", 0),
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert any(t.startswith("Part I.") for t in titles)
    assert any(t.startswith("Part II.") for t in titles)


def test_a_lone_long_line_is_not_promoted_on_its_word_alone(vtb):
    page = _banner_page([
        ("Introduction", "1", 0),
        ("Section rates were renegotiated annually by the standing committee",
         "", 0),
        ("1. A colonial problem", "23", 0),
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert not any(t.startswith("Section rates") for t in titles)


def test_a_part_ends_where_the_contents_stops_setting_lines_inside_it(vtb):
    page = _banner_page([
        ("Introduction", "1", 0),
        ("Part I: BETWEEN THE BLOCS AND EVERYTHING THEY CONTAINED", "", 0),
        ("2. Yugoslavia", "25", 4),
        ("3. Greece", "38", 4),
        ("Conclusion", "207", 0),
    ])
    ents = vtb.parse_printed_toc(page)[0]
    by = {e.title: e.depth for e in ents}
    assert by["Conclusion"] == min(by.values()), by


def test_a_chapter_set_level_with_its_part_still_belongs_to_it(vtb):
    page = _banner_page([
        ("Part I. Poverty finance and the antinomies of colonialism", "", 11),
        ("1. A colonial problem", "23", 0),
        ("2. Nascent neoliberalism", "45", 0),
        ("Part II. Making markets for poverty finance", "", 11),
        ("4. Commercialising community", "85", 0),
    ])
    ents = vtb.parse_printed_toc(page)[0]
    top = min(e.depth for e in ents)
    assert [e.title for e in ents if e.depth == top] == [
        "Part I. Poverty finance and the antinomies of colonialism",
        "Part II. Making markets for poverty finance"]


def _plain_page(html):
    return ["<h1>Contents</h1>" + html]


def test_a_contents_page_without_a_table_is_read_from_its_headings_too(vtb):
    page = _plain_page(
        "<h2>CHAPTER ONE</h2><p>The Collapse of the Middle Ages</p>"
        "<p>CHAPTER TWO</p><p>Martin Luther and the Common People</p>")
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert titles == ["CHAPTER ONE. The Collapse of the Middle Ages",
                      "CHAPTER TWO. Martin Luther and the Common People"], titles


def test_a_line_broken_inside_a_paragraph_keeps_its_space(vtb):
    page = _plain_page(
        "<p>CHAPTER ONE</p>"
        "<p>“All’s Right with the World”:<br/>The Collapse of the Middle Ages</p>")
    t = vtb.parse_printed_toc(page)[0][0].title
    assert "World”: The Collapse" in t, t


def test_a_title_finished_on_the_next_line_is_put_back_together(vtb):
    page = _plain_page(
        "<p>CHAPTER SEVEN</p>"
        "<p>The Rise of the Working Classes: Trade Unions and Socialism,</p>"
        "<p>1871–1914</p>")
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert titles == ["CHAPTER SEVEN. The Rise of the Working Classes: "
                      "Trade Unions and Socialism, 1871–1914"], titles


def test_a_bare_folio_on_a_table_less_page_is_not_a_title(vtb):
    page = _plain_page("<p>Acknowledgements</p><p>vii</p>"
                       "<p>Introduction</p><p>viii</p>")
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert titles == ["Acknowledgements", "Introduction"], titles


def test_a_contents_rendered_as_a_list_is_read_with_its_folios(vtb):
    body = ("<h2><b>Citadel of Sin: The John Looney Story</b></h2>"
            "<h3><b>Contents</b></h3><ul style=\"list-style-type: none;\">"
            "<li>Forward .....1</li>"
            "<li>Chapter 1: Home, home in Illinois.....5</li>"
            "<li>Chapter 2: A mighty good line.....13</li>"
            "<li>Chapter 3: Extra! Extra!.....25</li>"
            "<li>Chapter 4: A good whippin’ .....35</li>"
            "<li>Chapter 5: March madness.....41</li>"
            "<li>Sources .....121</li></ul>")
    entries, pages = vtb.parse_printed_toc([body], book_title="Citadel of Sin: The John Looney Story")
    assert pages == {0}
    assert [(e.title, e.folio) for e in entries] == [
        ("Forward", 1), ("Chapter 1: Home, home in Illinois", 5),
        ("Chapter 2: A mighty good line", 13), ("Chapter 3: Extra! Extra!", 25),
        ("Chapter 4: A good whippin’", 35), ("Chapter 5: March madness", 41),
        ("Sources", 121)], entries


def test_a_designation_is_not_swallowed_by_the_one_before_it(vtb):
    page = _plain_page("<p>CHAPTER ONE</p><p>CHAPTER TWO</p><p>A Real Title</p>")
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert titles == ["CHAPTER ONE", "CHAPTER TWO. A Real Title"], titles


def test_a_page_that_merely_mentions_contents_is_not_one(vtb):
    prose = ("<p>Conventional thermos bottles will keep liquids hot for about "
             "24 hours. If they freeze, thaw them carefully to prevent "
             "bursting. The top should be opened and the contents allowed to "
             "melt slowly before drinking any of it at all.</p>") * 2
    assert vtb.parse_printed_toc([prose])[0] == []


def test_a_page_headed_table_of_contents_still_counts(vtb):
    page = ["<p>FIRST AID TABLE OF CONTENTS</p>"
            "<p>Chapter One: Fundamental Criteria for First Aid</p>"
            "<p>Chapter Two: Basic Measures for First Aid</p>"]
    assert vtb.parse_printed_toc(page)[1] == {0}


def _cells_page(rows):
    """A contents page whose rows are given as explicit cell lists, so a
    blank leading cell can be expressed."""
    out = ["<h1>Contents</h1><table>"]
    for cells in rows:
        out.append("<tr>" + "".join("<td/>" if c is None else f"<td>{c}</td>"
                                    for c in cells) + "</tr>")
    return ["".join(out) + "</table>"]


def test_a_chapter_numbered_in_its_own_cell_is_not_dropped(vtb):
    page = _cells_page([
        ["<b>1</b>", "<b>A Brief History of Migration</b>"],
        [None, "The Global Economy"],
        ["<b>2</b>", "<b>Methods and Perspectives</b>"],
        [None, "Methods"],
        [None, "Alternative Perspectives"],
        ["Introduction", "1"],
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert "1 A Brief History of Migration" in titles, titles
    assert "2 Methods and Perspectives" in titles, titles


def test_a_blank_leading_cell_marks_what_belongs_under_a_chapter(vtb):
    page = _cells_page([
        ["<b>1</b>", "<b>A Brief History of Migration</b>"],
        [None, "The Political and Economic Contexts"],
        [None, "The Global Economy"],
        [None, "Asylum and Immigration"],
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert "The Global Economy" in titles, titles


def test_a_lone_cell_with_nothing_in_front_of_it_is_not_an_entry(vtb):
    page = _cells_page([
        ["<b>1</b>", "<b>A Brief History of Migration</b>"],
        [None, "The Global Economy"],
        ["LIBRARY OF CONGRESS"],
        ["Two Copies Received"],
        ["JAN 27 1908"],
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert "LIBRARY OF CONGRESS" not in titles, titles
    assert "Two Copies Received" not in titles, titles


def test_the_tables_own_column_heading_is_not_an_entry(vtb):
    page = _cells_page([
        [None, "Page"],
        ["<b>1</b>", "<b>A Brief History of Migration</b>"],
        [None, "The Global Economy"],
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert "Page" not in titles, titles


def test_a_title_broken_inside_a_table_cell_keeps_its_space(vtb):
    page = _cells_page([
        ["<b>5</b>", "<b>Impacts on Migrant Communities<br/>in the United Kingdom</b>"],
        [None, "Media Images and Public Understanding"],
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert any("Communities in the United Kingdom" in t for t in titles), titles


def test_a_chapters_byline_is_not_one_of_its_subsections(vtb):
    page = _cells_page([
        ["<b>1</b>", "<b>Introduction: Access from Above</b>", "1"],
        [None, "Joe Karaganis", None],
        ["<b>2</b>", "<b>The Genesis of Library Genesis</b>", "25"],
        [None, "Balázs Bodó", None],
        ["<b>3</b>", "<b>Shadow Libraries in India</b>", "49"],
        [None, "Lawrence Liang", None],
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert "Joe Karaganis" not in titles, titles
    assert "Balázs Bodó" not in titles, titles


def test_subsections_two_deep_are_still_read(vtb):
    page = _cells_page([
        ["<b>1</b>", "<b>A Brief History of Migration</b>", None],
        [None, "The Political and Economic Contexts", None],
        [None, "The Global Economy", None],
        [None, "Asylum and Immigration", None],
    ])
    titles = [e.title for e in vtb.parse_printed_toc(page)[0]]
    assert "The Global Economy" in titles, titles
