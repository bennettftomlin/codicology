"""What the property tests of model.sync_page found, shrunk to named cases.

Each is marked xfail (strict) until the carrying is mended: when one starts
to pass, the mark comes off and it stays as an ordinary test.
"""
import pytest

from codicology.model import Block, Page, sync_page


def _carried(htmls, new):
    page = Page(0, "p", [Block("text", h, label=f"L{i}") for i, h in enumerate(htmls)])
    n = sync_page(page, new)
    assert page.render() == new
    return n, [(b.label, b.html) for b in page.blocks]


# fixed 2026-11-19
@pytest.mark.parametrize("head, para", [
    ("<p>12</p>", "<p><i>Ibid.</i> goes on</p>"),
    ("<p>10 THE REBEL PASSION</p>", "<p><b>the</b> sentence goes on.</p>"),
    ("<ul><li>one</li></ul>", "<ul><li>two</li></ul>"),
    ("<table><tr><td>a</td></tr></table>", "<table><tr><td>b</td></tr></table>"),
    ("<blockquote><p>HEAD</p></blockquote>", "<blockquote><p>the text</p></blockquote>"),
])
def test_a_block_cut_whole_from_the_top_keeps_the_next_its_label_whatever_it_opens_with(head, para):
    """The case fixed for "<p>…" over "<p>the sentence…" (test_page_blocks),
    where the next block opens with two tags instead of one."""
    assert _carried([head, para], para) == (0, [("L0", ""), ("L1", para)])


# fixed 2026-11-19
def test_a_heading_retagged_beside_a_paragraph_given_a_class():
    assert _carried(["<p>a</p>", "<p>b</p>"], '<h2>a</h2><p class="y">b</p>') == \
        (0, [("L0", "<h2>a</h2>"), ("L1", '<p class="y">b</p>')])


# fixed 2026-11-19
def test_a_block_cut_beside_one_whose_opening_tag_changed():
    para = "<p>It kept its books in a fair hand.</p>"
    assert _carried(["<p>The firm was old.</p>", para],
                    para.replace("<p>", '<p class="noindent">')) == \
        (0, [("L0", ""), ("L1", para.replace("<p>", '<p class="noindent">'))])


@pytest.mark.xfail(strict=True, reason=(
    "a boundary inside a run of tokens that was only deleted is counted as "
    "straddled, though where it goes is no judgement"))
def test_two_whole_blocks_cut_together_straddle_nothing():
    assert _carried(["<p>a</p>", "<p>b</p>", "<p>c</p>", "<p>d</p>"], "<p>a</p><p>d</p>") == \
        (0, [("L0", "<p>a</p>"), ("L1", ""), ("L2", ""), ("L3", "<p>d</p>")])


@pytest.mark.xfail(strict=True, reason=(
    "a block cut while the blocks beside it are edited: the boundaries "
    "fall in one replaced run, and the last paragraph lands in the cut "
    "block (counted as straddled)"))
def test_a_block_cut_while_its_neighbours_are_edited():
    olds = [f"<p>u{k} the the</p>" for k in range(4)]
    assert _carried(olds, "<p>u0 the</p><p>u1 the the</p><p>u3 the</p>") == \
        (0, [("L0", "<p>u0 the</p>"), ("L1", "<p>u1 the the</p>"), ("L2", ""),
             ("L3", "<p>u3 the</p>")])


def test_a_rule_deleted_beside_a_retagged_rule_is_reported_as_a_judgement():
    # either rule could be the one kept: the boundary is a guess, so say so
    page = Page(0, "p", [Block("hr", "<hr/>", label="L0"),
                         Block("hr", '<hr class="x"/>', label="L1"),
                         Block("p", "<p>u2 v2</p>", label="L2")])
    assert sync_page(page, '<hr class="y"/><p>u2 v2</p>') == 1


def test_repeated_words_are_not_paired_across_a_block_boundary():
    assert _carried(["<p>u0 the the the AA A A</p>", "<p>u1 <i>the the the</i> AA A A</p>"],
                    "<p>u0 the the the A A</p><p>u1 the the the AA A A</p>") == \
        (0, [("L0", "<p>u0 the the the A A</p>"), ("L1", "<p>u1 the the the AA A A</p>")])


def test_words_swapped_between_blocks_stay_in_their_blocks():
    olds = ['<hr class="x"/>', "<p>u1 a the</p>", "<p>u2 the <br/></p>", "<hr/>", "<p>u4 the</p>"]
    new = '<hr class="x"/><p>u1 the the</p><p>u2 a <br/></p><hr/><p>u4</p>'
    assert _carried(olds, new) == (0, [("L0", '<hr class="x"/>'), ("L1", "<p>u1 the the</p>"),
                                       ("L2", "<p>u2 a <br/></p>"), ("L3", "<hr/>"), ("L4", "<p>u4</p>")])


def test_tags_swapped_between_blocks_are_reported_as_a_judgement():
    page = Page(0, "p", [Block("hr", "<hr/>", label="L0"), Block("p", "<p>u1</p>", label="L1"),
                         Block("h", "<h2>u2</h2>", label="L2")])
    assert sync_page(page, "<hr/><h2>u1</h2><p>u2</p>") >= 1


def test_text_put_in_at_a_boundary_is_reported_as_a_judgement():
    page = Page(0, "p", [Block("hr", "<hr/>", label="L0"), Block("t", "<i>the</i> u1", label="L1")])
    assert sync_page(page, '<hr class="y"/><i>the</i> <i>the</i> u1') == 1


def test_a_word_moved_as_its_wrapping_goes_does_not_misplace_the_blocks():
    assert _carried(["<p>u0 <i>the</i></p>", "<p>u1 <br/></p>"], "<p>u0</p><p>u1 the</p>") == \
        (0, [("L0", "<p>u0</p>"), ("L1", "<p>u1 the</p>")])


def test_an_element_opened_at_a_deleted_blocks_edge_goes_with_the_next_block():
    rest = ' <sup><a href="#fn-1" id="fnref-1">1</a></sup> u1 v1 w1'
    assert _carried(["<p>u0 v0 w0 the the</p>", "a" + rest, "<p>u2 v2</p>"],
                    "<i>a</i>" + rest + "<p>u2 v2</p>") == \
        (0, [("L0", ""), ("L1", "<i>a</i>" + rest), ("L2", "<p>u2 v2</p>")])
