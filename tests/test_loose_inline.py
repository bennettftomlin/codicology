"""Inline content the layout model left outside any block, joined to the block before it."""
import pytest


def test_the_repair_reaches_a_fragment_that_came_from_the_cache(vtb):
    item = vtb.PageItem(html='<p>53.</p><i>Ibid.</i>, p. 51.')
    assert vtb.refold_cached_fragments([item])[0].html \
        == '<p>53. <i>Ibid.</i>, p. 51.</p>'


def test_a_fragment_that_needs_nothing_is_not_reparsed(vtb):
    for html in ("<p>one</p><p>two</p>", "<p>x</p><hr/>",
                 "<figure><img src=\"f.jpg\"/></figure>"):
        assert not vtb._CLOSED_EARLY.search(html), html


def test_a_note_whose_number_closed_without_it_is_made_whole(vtb):
    out = vtb._to_xhtml('<p>53.</p><i>Ibid.</i>, p. 51.')
    assert out == '<p>53. <i>Ibid.</i>, p. 51.</p>'
    assert vtb.NOTE_ENTRY_PLAIN.match(out)


def test_the_seam_is_a_word_boundary(vtb):
    assert vtb._to_xhtml("<p>Carbolines</p><i>beta</i>") \
        == "<p>Carbolines <i>beta</i></p>"


def test_but_not_where_the_punctuation_already_binds(vtb):
    # An index entry: no book writes "strategic ( continued)".
    assert vtb._to_xhtml("<p>strategic (</p><i>continued</i>)") \
        == "<p>strategic (<i>continued</i>)</p>"


def test_a_space_the_model_already_left_is_not_doubled(vtb):
    assert vtb._to_xhtml("<p>one </p><i>two</i>") == "<p>one <i>two</i></p>"


def test_loose_text_with_no_markup_of_its_own_is_taken_too(vtb):
    assert vtb._to_xhtml("<p>a</p>tail text") == "<p>a tail text</p>"


def test_two_paragraphs_stay_two_paragraphs(vtb):
    assert vtb._to_xhtml("<p>one</p><p>two</p>") == "<p>one</p><p>two</p>"


def test_a_rule_ends_the_run(vtb):
    # <p>…</p><hr/> is the commonest shape; folding the footnote rule into the paragraph would erase the boundary the footnote linker keys on.
    assert vtb._to_xhtml("<p>DEPARTMENT OF THE ARMY</p><hr/>") \
        == "<p>DEPARTMENT OF THE ARMY</p><hr/>"


def test_a_heading_is_not_swallowed_by_the_paragraph_before_it(vtb):
    assert vtb._to_xhtml("<p>prose</p><h2>CHAPTER TWO</h2>") \
        == "<p>prose</p><h2>CHAPTER TWO</h2>"


def test_a_table_is_left_where_the_model_put_it(vtb):
    out = vtb._to_xhtml("<p>above</p><table><tr><td>cell</td></tr></table>")
    assert out.startswith("<p>above</p><table>")


def test_nothing_is_folded_into_a_figure(vtb):
    out = vtb._to_xhtml('<figure><img src="f.jpg"/></figure>loose words')
    assert out.startswith('<figure><img src="f.jpg"/></figure>')


def test_a_whole_run_of_entries_is_separated_correctly(vtb):
    out = vtb._to_xhtml('<p>53.</p><i>Ibid.</i>, p. 51.'
                        '<p>54.</p><i>Ibid.</i>, p. 53.')
    assert out == ('<p>53. <i>Ibid.</i>, p. 51.</p>'
                   '<p>54. <i>Ibid.</i>, p. 53.</p>')


def test_the_entries_then_parse_as_a_group(vtb):
    notes = ("<h1>NOTES</h1><h2>Chapter One</h2>"
             + vtb._to_xhtml('<p>1.</p><i>Ibid.</i>, p. 51.')
             + vtb._to_xhtml('<p>2.</p><i>Ibid.</i>, p. 53.')
             + vtb._to_xhtml('<p>3.</p><i>Ibid.</i>, p. 55.'))
    bodies = ["<p>a<sup>1</sup>b<sup>2</sup>c<sup>3</sup></p>", notes]
    stats = vtb.link_notes(bodies, set())
    assert stats["linked"] == 3 and stats["unlinked"] == 0


@pytest.mark.parametrize("fragment, wrapped", [
    ("<b>Keep Your Hands Clean</b>", "<p><b>Keep Your Hands Clean</b></p>"),
    ("<b>Consumption</b> (See Tuberculosis)",
     "<p><b>Consumption</b> (See Tuberculosis)</p>"),
    ("<i>Dosage</i> to treat acute attacks of malaria:",
     "<p><i>Dosage</i> to treat acute attacks of malaria:</p>"),
    ("Figure 7 <i>(continued)</i>", "<p>Figure 7 <i>(continued)</i></p>"),
])
def test_a_fragment_with_no_block_in_it_is_a_paragraph(vtb, fragment, wrapped):
    assert vtb._to_xhtml(fragment) == wrapped
    assert vtb.refold_cached_fragments([vtb.PageItem(html=fragment)])[0].html \
        == wrapped, "and a warm rebuild gets it too"


def test_two_such_fragments_are_two_paragraphs_on_the_page(vtb):
    entries = ["<b>Consumption</b> (See Tuberculosis)",
               "<b>Contact dermatitis, 204, 421</b>"]
    page = "".join(i.html for i in vtb.refold_cached_fragments(
        [vtb.PageItem(html=e) for e in entries]))
    assert page == ("<p><b>Consumption</b> (See Tuberculosis)</p>"
                    "<p><b>Contact dermatitis, 204, 421</b></p>")


def test_loose_text_after_a_table_gets_a_paragraph_of_its_own(vtb):
    assert vtb._to_xhtml("<table><tr><td>cell</td></tr></table>Source: IEA") \
        == "<table><tr><td>cell</td></tr></table><p>Source: IEA</p>"


@pytest.mark.parametrize("fragment", [
    "<img/>",                                   # a picture waiting to be cut
    '<math display="block">x = 1</math>',       # an equation on its own line
    "<p>one</p><p>two</p>",
    '<figure><img src="f.jpg"/></figure>',
    "<h2>CHAPTER TWO</h2>",
])
def test_what_already_stands_as_a_block_is_left_as_it_is(vtb, fragment):
    assert vtb._to_xhtml(fragment) == fragment
    assert vtb._OPENS_ON_A_BLOCK.match(fragment)


def test_a_letter_in_the_middle_of_a_sentence_stays_in_the_sentence(vtb):
    assert vtb._to_xhtml("<p>where </p><math>\\alpha</math> is the share") \
        == "<p>where <math>\\alpha</math> is the share</p>"
