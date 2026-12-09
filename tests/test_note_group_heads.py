"""A notes section's group heads, however the book dresses them, and the guard against a half-recognised list."""


def notes_page(head_html):
    return ("<h1>NOTES</h1>" + head_html
            + "<ol><li>1. First source.</li><li>2. Second source.</li>"
              "<li>3. Third source.</li></ol>")


def test_a_head_wrapped_in_italics_is_recognised(vtb):
    bodies = ["<p>One.<sup>1</sup> Two.<sup>2</sup> Three.<sup>3</sup></p>",
              notes_page("<h2>\n  <i>Chapter One</i>\n</h2>")]
    start, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 1 and len(groups[0]) == 3


def test_a_bare_head_still_works(vtb):
    bodies = ["<p>One.<sup>1</sup> Two.<sup>2</sup> Three.<sup>3</sup></p>",
              notes_page("<h2>CHAPTER ONE</h2>")]
    _, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 1


def test_front_matter_sections_open_groups_too(vtb):
    for name in ("Introduction", "Preface", "Prologue", "Foreword",
                 "Conclusion", "Epilogue", "Afterword"):
        bodies = ["<p>One.<sup>1</sup> Two.<sup>2</sup> Three.<sup>3</sup></p>",
                  notes_page(f"<h2><i>{name}</i></h2>")]
        _, groups = vtb.parse_notes_section(bodies)
        assert len(groups) == 1, f"{name} did not open a group"


def test_the_notes_head_itself_is_not_a_group(vtb):
    bodies = ["<p>One.<sup>1</sup></p>",
              "<h1>Notes</h1><ol><li>1. a</li><li>2. b</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert groups == []


def test_an_index_heading_does_not_become_a_group(vtb):
    bodies = ["<p>One.<sup>1</sup> Two.<sup>2</sup> Three.<sup>3</sup></p>",
              notes_page("<h2><i>Chapter One</i></h2>")
              + "<h1>Index</h1><p>Aboriginal peoples, 45, 67</p>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 1


def test_a_heading_that_merely_opens_with_the_word_is_not_a_head(vtb):
    frag = notes_page("<h2>Chapter One was drafted twice</h2>")
    assert vtb.GROUP_HEAD.search(frag) is None


def test_an_unreadable_head_over_restarting_numbers_still_refuses(vtb):
    bodies = ["<p>A.<sup>1</sup> B.<sup>2</sup> C.<sup>3</sup></p>",
              "<h1>NOTES</h1><h2>Chapter One was drafted twice</h2>"
              "<ol><li>1. a</li><li>2. b</li><li>3. c</li></ol>"
              "<h2>Chapter Two was also drafted twice</h2>"
              "<ol><li>1. d</li><li>2. e</li><li>3. f</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert groups == []
    assert vtb.link_notes(bodies, dropped=set())["linked"] == 0


def group(page, count):
    return [(page, n, n * 10) for n in range(1, count + 1)]


def test_matching_pairs_agree(vtb):
    body = [group(0, 4), group(1, 25), group(2, 13), group(3, 21)]
    notes = [group(9, 4), group(9, 25), group(9, 13), group(9, 21)]
    assert vtb._paired_groups_agree(body, notes) is True


def test_a_list_shifted_by_one_is_caught(vtb):
    body = [group(0, 4), group(1, 25), group(2, 13), group(3, 21)]
    notes = [group(9, 25), group(9, 13), group(9, 21), group(9, 25)]
    assert vtb._paired_groups_agree(body, notes) is False


def test_one_chapter_disagreeing_does_not_condemn_the_book(vtb):
    body = [group(0, 20), group(1, 25), group(2, 13), group(3, 21)]
    notes = [group(9, 20), group(9, 25), group(9, 4), group(9, 21)]
    assert vtb._paired_groups_agree(body, notes) is True


def test_too_few_groups_to_judge_defers(vtb):
    body = [group(0, 12), group(1, 30)]
    notes = [group(9, 30), group(9, 12)]
    assert vtb._paired_groups_agree(body, notes) is True
    assert vtb._paired_groups_agree(body, notes, min_judged=2) is False


def test_a_shifted_book_is_never_bound_across_the_shift(vtb):
    bodies = [
        "<p>Intro.<sup>1</sup> More.<sup>2</sup> Again.<sup>3</sup></p>",
        "<p>Ch1.<sup>1</sup> b.<sup>2</sup> c.<sup>3</sup> d.<sup>4</sup> "
        "e.<sup>5</sup> f.<sup>6</sup> g.<sup>7</sup> h.<sup>8</sup></p>",
        "<p>Ch2.<sup>1</sup> b.<sup>2</sup> c.<sup>3</sup></p>",
        "<h1>NOTES</h1><h2>An Unrecognisable Head</h2>"
        "<ol><li>1. i</li><li>2. ii</li><li>3. iii</li></ol>"
        "<h2>Chapter One</h2>"
        "<ol><li>1. a</li><li>2. b</li><li>3. c</li><li>4. d</li>"
        "<li>5. e</li><li>6. f</li><li>7. g</li><li>8. h</li></ol>"
        "<h2>Chapter Two</h2><ol><li>1. x</li><li>2. y</li><li>3. z</li></ol>",
    ]
    stats = vtb.link_notes(bodies, dropped=set())
    assert not stats["misaligned"]
    assert bodies[0].count('href="page_0003.xhtml#note-g0-') == 3   # i…iii
    assert bodies[1].count("noteref") == 8
    assert 'href="page_0003.xhtml#note-g1-8"' in bodies[1]           # a…h
    assert '<li id="note-g1-8"><a href="page_0001.xhtml#ref-g1-8">8.</a> h</li>' \
        in bodies[3]
    # and chapter two's three reach x…z, not chapter one's
    assert 'href="page_0003.xhtml#note-g2-3"' in bodies[2]
    assert '<li id="note-g2-3"><a href="page_0002.xhtml#ref-g2-3">3.</a> z</li>' \
        in bodies[3]


def test_two_alignments_that_both_fit_are_refused(vtb):
    def chap(name, letter, count):
        return (f"<h2>{name}</h2><ol>"
                + "".join(f"<li>{k}. {letter}{k}</li>"
                          for k in range(1, count + 1)) + "</ol>")
    prose = "<p>c." + "".join(f"<sup>{k}</sup>" for k in range(1, 6)) + "</p>"
    bodies = [prose, prose,
              "<h1>NOTES</h1>" + chap("Chapter One", "a", 9)
              + chap("Chapter Two", "b", 5) + chap("Chapter Three", "c", 5)
              + chap("Chapter Four", "d", 5)]
    stats = vtb.link_notes(bodies, dropped=set())
    assert stats["linked"] == 0 and stats["misaligned"] is True
    assert "noteref" not in bodies[0] and "noteref" not in bodies[1]


def test_a_chapter_whose_notes_are_one_citation_keeps_its_neighbour_honest(vtb):
    def run(letter, count):
        return "<ol>" + "".join(f"<li>{k}. {letter}{k}</li>"
                                for k in range(1, count + 1)) + "</ol>"
    def prose(count):
        return "<p>x" + "".join(f"<sup>{k}</sup>" for k in range(1, count + 1)) + "</p>"
    bodies = [
        prose(1), prose(4), prose(6), prose(5),
        "<h1>NOTES</h1><h2>Preface</h2><ol><li>1. only</li></ol>"
        + "<h2>Introduction</h2>" + run("a", 4)
        + "<h2>Chapter One</h2>" + run("c", 6)
        + "<h2>Chapter Two</h2>" + run("d", 5),
    ]
    stats = vtb.link_notes(bodies, dropped=set())
    assert stats["linked"] == 16 and not stats["misaligned"], stats
    assert stats["groups"] == 4, stats
    assert 'href="page_0004.xhtml#note-g0-1"' in bodies[0], "preface's own note"
    assert '<li id="note-g0-1"><a href="page_0000.xhtml#ref-g0-1">1.</a> only</li>' \
        in bodies[4]
    assert bodies[1].count("noteref") == 4
    assert '<li id="note-g1-1"><a href="page_0001.xhtml#ref-g1-1">1.</a> a1</li>' \
        in bodies[4]
    assert '<li id="note-g3-5"><a href="page_0003.xhtml#ref-g3-5">5.</a> d5</li>' \
        in bodies[4]


def ungrouped(head="<h1>Notes</h1>", n=6, tail=""):
    items = "".join(f"<li>{k}. Source {k}.</li>" for k in range(1, n + 1))
    return head + "<ol>" + items + "</ol>" + tail


def test_a_single_continuous_sequence_binds(vtb):
    bodies = ["<p>A.<sup>1</sup> B.<sup>2</sup> C.<sup>3</sup></p>",
              "<p>D.<sup>4</sup> E.<sup>5</sup> F.<sup>6</sup></p>",
              ungrouped()]
    start, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 1 and len(groups[0]) == 6
    stats = vtb.link_notes(bodies, dropped=set())
    assert stats["linked"] == 6 and stats["unlinked"] == 0


def test_a_note_cited_twice_still_binds_once_backwards(vtb):
    bodies = ["<p>A.<sup>1</sup> B.<sup>2</sup> C.<sup>3</sup> "
              "again.<sup>2</sup> and.<sup>4</sup></p>",
              ungrouped(n=4)]
    stats = vtb.link_notes(bodies, dropped=set())
    assert stats["linked"] == 5
    assert bodies[0].count('epub:type="noteref"') == 5
    assert bodies[1].count("#ref-") == 4, "one backlink per note, not per marker"


def test_numbers_that_restart_without_a_heading_still_refuse(vtb):
    bodies = ["<p>A.<sup>1</sup> B.<sup>2</sup> C.<sup>3</sup></p>",
              "<h1>Notes</h1><ol><li>1. a</li><li>2. b</li><li>3. c</li>"
              "<li>1. d</li><li>2. e</li><li>3. f</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert groups == []
    assert vtb.link_notes(bodies, dropped=set())["linked"] == 0


def test_the_bibliography_after_it_is_not_swallowed(vtb):
    bodies = ["<p>A.<sup>1</sup> B.<sup>2</sup> C.<sup>3</sup></p>",
              ungrouped(n=3),
              "<h1>Bibliography</h1><ol><li>4. Adams, A. Some Book.</li>"
              "<li>5. Brown, B. Another Book.</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 1
    assert [n for _, n, _ in groups[0]] == [1, 2, 3]


def test_a_grouped_book_never_reaches_the_fallback(vtb):
    bodies = ["<p>A.<sup>1</sup> B.<sup>2</sup> C.<sup>3</sup></p>",
              "<p>D.<sup>1</sup> E.<sup>2</sup> F.<sup>3</sup></p>",
              "<h1>NOTES</h1><h2>Chapter One</h2>"
              "<ol><li>1. a</li><li>2. b</li><li>3. c</li></ol>"
              "<h2>Chapter Two</h2>"
              "<ol><li>1. d</li><li>2. e</li><li>3. f</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 2, "the grouped path was bypassed"


def test_too_few_entries_to_be_a_notes_section(vtb):
    bodies = ["<p>A.<sup>1</sup></p>",
              "<h1>Notes</h1><ol><li>1. Only one.</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert groups == []


def test_a_group_head_may_number_without_a_period(vtb):
    bodies = ["<p>Prose with a marker.<sup>1</sup> And another.<sup>2</sup></p>",
              "<h1>Notes</h1><h2>1 capital and crises</h2>"
              "<ol><li>1. Schor and Jorgenson, 2019.</li>"
              "<li>2. Piketty, 2014.</li></ol>"]
    start, groups = vtb.parse_notes_section(bodies)
    assert start == 1
    assert [len(g) for g in groups] == [2]


def test_the_numbered_head_still_parses_with_its_period(vtb):
    bodies = ["<p>A marker.<sup>1</sup> Another.<sup>2</sup></p>",
              "<h1>Notes</h1><h2>1. Capital and crises</h2>"
              "<p><sup>1</sup> First.</p><p><sup>2</sup> Second.</p>"]
    start, groups = vtb.parse_notes_section(bodies)
    assert [len(g) for g in groups] == [2]



def _run(start, count):
    return "".join(f"<li>{n}. Source {n}.</li>"
                   for n in range(start, start + count))


def test_a_return_to_one_opens_a_group(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup>c<sup>3</sup></p>",
              "<p>d<sup>1</sup>e<sup>2</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2><ol>" + _run(1, 3)
              + '</ol><p style="text-align:center"><i>2. Dressed As Prose</i></p>'
                "<ol>" + _run(1, 2) + "</ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [len(g) for g in groups] == [3, 2]
    assert [n for _, n, _ in groups[1]] == [1, 2]


def test_the_head_the_patterns_miss_needs_no_head_at_all(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup>c<sup>3</sup></p>",
              "<p>d<sup>1</sup>e<sup>2</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2><ol>" + _run(1, 3)
              + "</ol><ol>" + _run(1, 2) + "</ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [len(g) for g in groups] == [3, 2]


def test_a_repeated_number_is_damage_not_a_boundary(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup>c<sup>3</sup>d<sup>4</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<ol><li>1. One.</li><li>2. Two.</li>"
              "<li>2. Two again.</li><li>4. Four.</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 1 and len(groups[0]) == 4


def test_a_group_whose_own_notes_open_one_one_stays_whole(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<ol><li>1. One.</li><li>1. One again.</li>"
              "<li>2. Two.</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert len(groups) == 1 and len(groups[0]) == 3


def test_a_restart_at_a_head_does_not_open_two_groups(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup></p>", "<p>c<sup>1</sup></p>",
              "<h1>NOTES</h1><h2>CHAPTER ONE</h2><ol>" + _run(1, 2)
              + "</ol><h2>CHAPTER TWO</h2><ol>" + _run(1, 1) + "</ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [len(g) for g in groups] == [2, 1]


def test_restart_split_groups_link_to_their_own_chapter(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup>c<sup>3</sup></p>",
              "<p>d<sup>1</sup>e<sup>2</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2><ol>" + _run(1, 3)
              + "</ol><ol>" + _run(1, 2) + "</ol>"]
    stats = vtb.link_notes(bodies, set())
    assert stats["groups"] == 2 and not stats["misaligned"]
    assert stats["linked"] == 5
    assert 'href="page_0002.xhtml#note-g1-1"' in bodies[1]
    assert 'href="page_0002.xhtml#note-g0-1"' in bodies[0]



def _br_run(first, count):
    return ("<p>" + f"{first}. Ibid., p. {first}."
            + "".join(f"<br/>\n  {n}. Ibid., p. {n}."
                      for n in range(first + 1, first + count))
            + "</p>")


def test_a_br_divided_run_yields_every_entry(vtb):
    bodies = ["<p>" + "".join(f"x<sup>{n}</sup>" for n in range(1, 6)) + "</p>",
              "<h1>NOTES</h1><h2>Introduction</h2><ol>" + _run(1, 2) + "</ol>"
              + _br_run(3, 3)]
    _, groups = vtb.parse_notes_section(bodies)
    assert [n for _, n, _ in groups[0]] == [1, 2, 3, 4, 5]


def test_a_br_run_links_and_anchors_each_entry(vtb):
    bodies = ["<p>" + "".join(f"x<sup>{n}</sup>" for n in range(1, 6)) + "</p>",
              "<h1>NOTES</h1><h2>Introduction</h2><ol>" + _run(1, 2) + "</ol>"
              + _br_run(3, 3)]
    stats = vtb.link_notes(bodies, set())
    assert stats["linked"] == 5 and stats["unlinked"] == 0
    assert '<p id="note-g0-3"><a href="page_0000.xhtml#ref-g0-3">3.</a>' in bodies[1]
    for n in (4, 5):
        assert f'<a id="note-g0-{n}" href="page_0000.xhtml#ref-g0-{n}">{n}.</a>' \
            in bodies[1]
    for n in (3, 4, 5):
        assert f'href="page_0001.xhtml#note-g0-{n}"' in bodies[0]
    assert "<br/>\n  <a id=\"note-g0-4\"" in bodies[1]



def _br_sup_run(first, count):
    return ("<p><sup>" + str(first) + "</sup>Ibid., p. " + str(first) + "."
            + "".join(f"<br/> <sup>{n}</sup>Ibid., p. {n}."
                      for n in range(first + 1, first + count))
            + "</p>")


def test_a_superscript_run_yields_every_entry(vtb):
    bodies = ["<p>" + "".join(f"x<sup>{n}</sup>" for n in range(1, 6)) + "</p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<p><sup>1</sup>One.</p><p><sup>2</sup>Two.</p>" + _br_sup_run(3, 3)]
    _, groups = vtb.parse_notes_section(bodies)
    assert [n for _, n, _ in groups[0]] == [1, 2, 3, 4, 5]


def test_a_superscript_run_keeps_its_superscripts_when_anchored(vtb):
    bodies = ["<p>" + "".join(f"x<sup>{n}</sup>" for n in range(1, 6)) + "</p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<p><sup>1</sup>One.</p><p><sup>2</sup>Two.</p>" + _br_sup_run(3, 3)]
    stats = vtb.link_notes(bodies, set())
    assert stats["linked"] == 5 and stats["unlinked"] == 0
    for n in (4, 5):
        assert (f'<sup><a id="note-g0-{n}" href="page_0000.xhtml#ref-g0-{n}">'
                f'{n}</a></sup>') in bodies[1]
    for n in (3, 4, 5):
        assert f'href="page_0001.xhtml#note-g0-{n}"' in bodies[0]
    assert "<br/> <sup><a id=\"note-g0-4\"" in bodies[1]


def test_superscript_numbers_that_do_not_climb_are_not_a_run(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup>c<sup>3</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<p><sup>1</sup>One.</p><p><sup>2</sup>Two.</p>"
              "<p><sup>3</sup>Written at:<br/> <sup>14</sup>Rue de la Paix"
              "<br/> <sup>2</sup>Floor</p>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [n for _, n, _ in groups[0]] == [1, 2, 3]


def test_a_run_is_only_read_in_the_dress_its_own_first_entry_wears(vtb):
    plain_open_sup_run = "<p>3. Ibid., p. 3.<br/> <sup>4</sup>Ibid., p. 4.</p>"
    sup_open_plain_run = "<p><sup>3</sup>Ibid., p. 3.<br/> 4. Ibid., p. 4.</p>"
    assert vtb._br_run_notes(plain_open_sup_run, sup=True) == []
    assert vtb._br_run_notes(plain_open_sup_run) == []
    assert vtb._br_run_notes(sup_open_plain_run, sup=True) == []
    assert vtb._br_run_notes(sup_open_plain_run) == []


def test_the_shape_eagle_forgotten_actually_prints(vtb):
    run = ('<p><sup>17</sup>Chicago <i>Tribune</i>, June 27, 1893.'
           '<br/> <sup>18</sup><i>Ibid.</i>, June 28, 1893.'
           '<br/> <sup>19</sup><i>Ibid.</i>, June 28, 1893.'
           '<br/> <sup>20</sup><i>Ibid.</i></p>')
    assert [n for _, _, n in vtb._br_run_notes(run, sup=True)] == [18, 19, 20]


def test_numbers_that_do_not_climb_are_not_a_run(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup>c<sup>3</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<ol><li>1. One.</li><li>2. Two.</li></ol>"
              "<p>3. Written at:<br/>14. Rue de la Paix<br/>2. Floor</p>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [n for _, n, _ in groups[0]] == [1, 2, 3]


def test_a_run_is_taken_whole_or_not_at_all(vtb):
    bodies = ["<p>a<sup>1</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<p>1. One.<br/>2. Two.<br/>2. Two again.<br/>4. Four.</p>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [n for _, n, _ in groups[0]] == [1]


def test_a_br_run_inside_running_prose_is_never_examined(vtb):
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2>"
              "<ol><li>1. One.</li><li>2. Two.</li></ol>"
              "<p>The vote stood as follows:<br/>3. For<br/>4. Against</p>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [n for _, n, _ in groups[0]] == [1, 2]


def test_a_br_run_at_a_chapter_tail_keeps_its_own_group(vtb):
    bodies = ["<p>" + "".join(f"x<sup>{n}</sup>" for n in range(1, 5)) + "</p>",
              "<p>y<sup>1</sup>y<sup>2</sup></p>",
              "<h1>NOTES</h1><h2>Introduction</h2><ol>" + _run(1, 1) + "</ol>"
              + _br_run(2, 3)
              + "<h2>CHAPTER ONE</h2><ol>" + _run(1, 2) + "</ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [[n for _, n, _ in g] for g in groups] == [[1, 2, 3, 4], [1, 2]]
    stats = vtb.link_notes(bodies, set())
    assert stats["linked"] == 6 and not stats["misaligned"]


def test_title_heads_in_front_of_chapter_one_open_groups(vtb):
    bodies = ["<p>Epigraph.<sup>1</sup></p>",
              "<p>Intro.<sup>1</sup> b.<sup>2</sup> c.<sup>3</sup> d.<sup>4</sup></p>",
              "<p>Ch1.<sup>1</sup> b.<sup>2</sup> c.<sup>3</sup></p>",
              "<h1>Notes</h1><h2><i>On the Prospect of Planting Arts</i></h2>"
              "<ol><li>1. Berkeley.</li></ol>"
              "<h3><i>Introduction: The Embrace of Empire</i></h3>"
              "<ol><li>1. a</li><li>2. b</li><li>3. c</li><li>4. d</li></ol>"
              "<h2>1. <i>The Origins of Colonial Society</i></h2>"
              "<ol><li>1. x</li><li>2. y</li><li>3. z</li></ol>"]
    _, groups = vtb.parse_notes_section(bodies)
    assert [len(g) for g in groups] == [1, 4, 3]


def test_a_section_of_title_heads_alone_links_only_when_it_matches_the_body(vtb):
    def book(ch2_calls):
        return ["<p>A.<sup>1</sup> B.<sup>2</sup> C.<sup>3</sup> D.<sup>4</sup></p>",
                "<p>" + "".join(f"x.<sup>{k}</sup> " for k in range(1, ch2_calls + 1)) + "</p>",
                "<h1>Notes</h1><h2>Behind the Hysteria</h2>"
                "<ol><li>1. a</li><li>2. b</li><li>3. c</li><li>4. d</li></ol>"
                "<h2>Putting the Campaign in Context</h2>"
                "<ol><li>1. e</li><li>2. f</li></ol>"]
    bodies = book(2)
    assert vtb.link_notes(bodies, dropped=set())["linked"] == 6
    bodies = book(5)            # the body does not say what the notes say
    assert vtb.link_notes(bodies, dropped=set())["linked"] == 0
