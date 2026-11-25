"""Two faults that left every footnote of Sticky Power plain (2026-11-25).

A table's own "Notes", set under it, was counted as the book's notes
section, and the footnote pass was refused its numbered calls. And on its
born-digital pages the layer's superscript figures replaced the reading's
own figures inside <sup>, so the feet read <sup>⁴</sup>.
"""
from codicology.notes import count_notes_heads, link_footnotes
from codicology.reconcile import _raised_already

TABLE = ("<table><tr><td>Iceland</td><td>895<sup>1</sup></td></tr>"
         "<tr><td>Cyprus</td><td>12<sup>2</sup></td></tr></table>")
ENTRIES = ("<p><sup>1</sup> Estimates from counterparty data.</p>"
           "<p><sup>2</sup> Minor role as a conduit.</p>"
           "<p><sup>3</sup> See the text.</p>")


def test_a_notes_line_under_a_table_is_the_tables_own():
    page = TABLE + "<p>Source: adapted from Haberly (2020).</p><p>Notes</p>" + ENTRIES
    assert count_notes_heads(["<p>Prose.</p>", page]) == 0


def test_a_notes_heading_straight_under_a_table_is_the_tables_own():
    page = TABLE + "<h3>Notes</h3>" + ENTRIES
    assert count_notes_heads(["<p>Prose.</p>", page]) == 0


def test_a_notes_line_after_prose_still_opens_a_section():
    page = "<p>The chapter ends here, as chapters do.</p><p>Notes</p>" + ENTRIES
    assert count_notes_heads(["<p>Prose.</p>", page]) == 1


def test_a_notes_line_after_a_tables_prose_still_opens_a_section():
    page = (TABLE + "<p>Source: x.</p><p>The chapter goes on.</p>"
            "<p>And it ends.</p><p>Notes</p>" + ENTRIES)
    assert count_notes_heads(["<p>Prose.</p>", page]) == 1


def test_a_book_whose_only_notes_head_is_a_tables_links_its_footnotes():
    pages = ["<p>The firm sold its receivables as securities.<sup>1</sup> "
             "These could be sold on.</p><hr/>"
             "<p><sup>1</sup> It also lent against its suppliers.</p>",
             TABLE + "<p>Source: x.</p><p>Notes</p>" + ENTRIES]
    n = count_notes_heads(pages)
    assert n == 0
    stats = link_footnotes(pages, allow_numbered=(n == 0))
    assert stats["linked"] >= 1
    assert 'href="#fn' in pages[0]


def _parts(html):
    import re
    return re.split(r"(<[^>]+>)", html)


def test_a_figure_already_raised_keeps_its_digits():
    parts = _parts("<p><sup>4</sup> That is</p>")
    k = parts.index("4")
    assert _raised_already(parts, k, "4", "⁴")
    parts = _parts("<p><sup>10</sup> Most</p>")
    assert _raised_already(parts, parts.index("10"), "10", "1⁰")
    assert _raised_already(parts, parts.index("10"), "10", "¹⁰")


def test_a_figure_not_raised_is_not_this_case():
    parts = _parts("<p>page 4 of it</p>")
    k = next(i for i, p in enumerate(parts) if "4" in p)
    assert not _raised_already(parts, k, "4", "⁴")
    parts = _parts("<p><sup>4</sup> That</p>")
    assert not _raised_already(parts, parts.index("4"), "4", "5")
