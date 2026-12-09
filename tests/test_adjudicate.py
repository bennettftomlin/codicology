"""The adjudication ladder, rung by rung, and its refusals."""
from collections import Counter

from codicology import adjudicate as adj


def test_hyphenation_is_policy_not_dispute(vtb):
    ours = adj.tokens("The crys-\ntallized plan improved.")
    theirs = adj.tokens("The crystallized plan improved.")
    assert adj.align_disputes(ours, theirs) == []


def test_diacritics_fold_for_comparison_only(vtb):
    v = adj.adjudicate_pair("reëntry", "reentry", Counter())
    assert v["rung"] == "fold"
    assert v["winner"] == "reëntry", "the faithful form must ship"


def test_the_lexicon_rescues_a_coinage(vtb):
    lex = Counter({"kvothe": 212})
    v = adj.adjudicate_pair("Kvothe", "Kvo1he", lex)
    # "Kvo1he" carries a digit — not even a WORD token — but test the pure
    # letter case too:
    v2 = adj.adjudicate_pair("Kvothe", "Kvothc", lex)
    assert v2["rung"] == "lexicon" and v2["winner"] == "Kvothe"


def test_the_lexicon_works_in_both_directions(vtb):
    lex = Counter({"halsted": 14})
    v = adj.adjudicate_pair("Haisted", "Halsted", lex)
    assert v["rung"] == "lexicon" and v["winner"] == "Halsted"


def test_dictionary_defeats_a_non_word_both_ways(vtb):
    lex = Counter()
    v = adj.adjudicate_pair("prisoners", "prisoncrs", lex)
    assert v["rung"] == "dictionary" and v["winner"] == "prisoners"
    v = adj.adjudicate_pair("conscented", "consented", lex)
    assert v["rung"] == "dictionary" and v["winner"] == "consented"


def test_two_words_abstain_without_deeper_evidence(vtb):
    v = adj.adjudicate_pair("property", "properly", Counter())
    assert v["rung"] == "abstain" and v["winner"] is None


def test_two_non_words_abstain_never_coin_flip(vtb):
    v = adj.adjudicate_pair("mcisaac", "mcisaas", Counter())
    assert v["rung"] == "abstain"


def test_a_hapax_coinage_gets_no_lexicon_protection(vtb):
    lex = adj.build_lexicon([["kvothe"], ["denna"], ["denna"], ["denna"]])
    assert "denna" in lex and "kvothe" not in lex


def test_alignment_ignores_furniture_asymmetry(vtb):
    ours = adj.tokens("The strike ended in July.")
    theirs = adj.tokens("EAGLE FORGOTTEN The strike ended in July.")
    assert adj.align_disputes(ours, theirs) == []


def test_alignment_finds_the_real_replacement(vtb):
    """The third element is the witness-token index — geometry's handle;
    the fourth is ours — the word's address in the book."""
    ours = adj.tokens("the prisoners were moved")
    theirs = adj.tokens("the prisoncrs were moved")
    pairs = adj.align_disputes(ours, theirs)
    assert pairs == [("prisoners", "prisoncrs", 1, 1)]


def test_wade_giles_survives_the_lexicon_path(vtb):
    lex = adj.build_lexicon([["chü", "chingnien"]] * 4)
    v = adj.adjudicate_pair("ch'ü", "ch'ii", lex)
    assert v["rung"] == "lexicon" and v["winner"] == "ch'ü"


def test_the_apparatus_is_lexical(vtb):
    v = adj.adjudicate_pair("ff", "f", Counter())
    assert v["rung"] == "abstain"
    v = adj.adjudicate_pair("op", "of", Counter())
    assert v["rung"] == "abstain"


def test_single_letters_are_not_words_except_a_i_o(vtb):
    assert not adj._is_word("x")
    assert adj._is_word("a") and adj._is_word("i") and adj._is_word("o")
    v = adj.adjudicate_pair("ax", "x", Counter())
    assert v["rung"] == "dictionary" and v["winner"] == "ax"


def _tsv(rows):
    """Real TSV column order: level, page, block, par, line, word, then
    geometry, conf, text — the line key is (page, block, par, line)."""
    head = "\t".join(["level"] * 12)
    return head + "\n" + "\n".join(
        "\t".join(map(str, [5, 1, b, p, ln, wn, x, y, w, h, 96, t]))
        for b, p, ln, wn, x, y, w, h, t in rows)


def test_tsv_tokens_carry_normalized_boxes(vtb):
    tsv = _tsv([(1, 1, 1, 1, 100, 50, 80, 20, "the"),
                (1, 1, 1, 2, 200, 50, 120, 20, "prisoners")])
    toks, boxes, _ = adj._tsv_tokens(tsv, 1000, 1000)
    assert toks == ["the", "prisoners"]
    assert boxes[1] == [0.2, 0.05, 0.32, 0.07]


def test_tsv_hyphen_join_unions_both_fragments(vtb):
    tsv = _tsv([(1, 1, 1, 1, 500, 50, 90, 20, "crys-"),
                (1, 1, 2, 1, 100, 90, 110, 20, "tallized"),
                (1, 1, 2, 2, 250, 90, 70, 20, "plan")])
    toks, boxes, _ = adj._tsv_tokens(tsv, 1000, 1000)
    assert toks == ["crystallized", "plan"]
    assert boxes[0] == [0.1, 0.05, 0.59, 0.11], \
        "the union spans line end to next line's fragment"


def test_line_edge_tokens_pull_context_across_the_wrap(vtb):
    tsv = _tsv([(1, 1, 1, 1, 100, 50, 80, 20, "she"),
                (1, 1, 1, 2, 200, 50, 120, 20, "request"),
                (1, 1, 2, 1, 100, 90, 90, 20, "whether"),
                (1, 1, 2, 2, 210, 90, 70, 20, "any")])
    toks, boxes, cboxes = adj._tsv_tokens(tsv, 1000, 1000)
    assert toks == ["she", "request", "whether", "any"]
    # "request" ends line 1: its crop box reaches down to "whether"
    assert cboxes[1] == [0.1, 0.05, 0.32, 0.11]
    # "whether" opens line 2: its crop box reaches up to "request"
    assert cboxes[2] == [0.1, 0.05, 0.32, 0.11]
    # mid-line tokens keep their own box
    assert cboxes[0] == boxes[0]


def test_tsv_tokens_match_the_plain_tokenizer(vtb):
    tsv = _tsv([(1, 1, 1, 1, 0, 0, 9, 9, "don’t"),
                (1, 1, 1, 2, 20, 0, 9, 9, "stop—ever"),
                (1, 1, 1, 3, 40, 0, 9, 9, "242ff.")])
    toks, boxes, cboxes = adj._tsv_tokens(tsv, 100, 100)
    assert toks == adj.tokens("don’t stop—ever 242ff.")
    assert len(toks) == len(boxes) == len(cboxes)


def test_edge_context_refuses_distant_neighbors(vtb):
    tsv = _tsv([(1, 1, 1, 1, 100, 50, 80, 20, "paragraph"),
                (1, 1, 1, 2, 200, 50, 90, 20, "ends"),
                (2, 1, 1, 1, 100, 900, 70, 20, "footnote")])
    toks, boxes, cboxes = adj._tsv_tokens(tsv, 1000, 1000)
    assert toks == ["paragraph", "ends", "footnote"]
    assert cboxes[1] == boxes[1], "the footnote is not this line's wrap"


def test_a_numeral_cannot_be_outvoted(vtb):
    lex = Counter({"a": 500})
    v = adj.adjudicate_pair("XXXII", "a", lex)
    assert v["rung"] == "abstain" and v.get("note") == "roman numeral"
    v = adj.adjudicate_pair("xxxii", "xxxti", Counter())
    assert v["rung"] == "abstain", "front-matter folios count too"


def test_roman_syntax_keeps_real_words_out(vtb):
    assert adj._is_roman("XXXII") and adj._is_roman("xxxii")
    assert adj._is_roman("XVI.") , "contents entries carry punctuation"
    assert not adj._is_roman("CIVIL"), "every letter Roman, grammar not"
    assert not adj._is_roman("Mix"), "mixed case is prose"
    assert not adj._is_roman("I"), "one letter stays a pronoun"
    v = adj.adjudicate_pair("civil", "civii", Counter())
    assert v["rung"] == "dictionary" and v["winner"] == "civil"


def _wpage(*toks):
    return [list(toks), [[0, 0, 0.1, 0.1]] * len(toks),
            [[0, 0, 0.1, 0.1]] * len(toks)]


def test_witness_stitches_where_the_book_joined(vtb):
    pages = {0: _wpage("the", "con-"), 1: _wpage("sulate", "closed")}
    n = adj._stitch_page_turns(pages, {0: "consulate", 1: "closed"})
    assert n == 1
    assert pages[0][0] == ["the", "consulate"]
    assert pages[1][0] == ["closed"]
    assert len(pages[1][1]) == 1 and len(pages[1][2]) == 1


def test_witness_keeps_fragments_where_the_book_refused(vtb):
    pages = {0: _wpage("of", "self-"), 1: _wpage("control", "it")}
    n = adj._stitch_page_turns(pages, {0: "self", 1: "it"})
    assert n == 0
    assert pages[0][0] == ["of", "self-"]
    assert pages[1][0] == ["control", "it"]


def test_stitch_reaches_across_a_dropped_blank(vtb):
    pages = {0: _wpage("con-"), 1: _wpage(), 2: _wpage("sulate", "was")}
    assert adj._stitch_page_turns(pages, {0: "consulate"}) == 1
    assert pages[0][0] == ["consulate"]
    assert pages[2][0] == ["was"]


def test_stitch_refuses_when_the_mirror_fails(vtb):
    pages = {0: _wpage("con-"), 5: _wpage("gress")}
    assert adj._stitch_page_turns(pages, {0: "consulate"}) == 0
    assert pages[0][0] == ["con-"]


def test_stitch_reads_past_the_running_head(vtb):
    pages = {0: _wpage("the", "con-"),
             1: _wpage("RUSSIAN", "PURGE", "sulate", "was")}
    n = adj._stitch_page_turns(pages, {0: "consulate"})
    assert n == 1
    assert pages[0][0] == ["the", "consulate"]
    assert pages[1][0] == ["RUSSIAN", "PURGE", "was"]
    assert len(pages[1][1]) == 3


def test_a_seam_is_not_a_list_of_disputes(vtb):
    ours = adj.tokens("alpha beta wanted nothing to gamma delta")
    theirs = adj.tokens("alpha beta wa a geere gamma delta")
    stats = Counter()
    assert adj.align_disputes(ours, theirs, stats) == []
    assert stats["seam"] == 3


def test_damage_survives_the_seam_rule(vtb):
    ours = adj.tokens("alpha the quick brown fox omega")
    theirs = adj.tokens("alpha thc qmck browu fux omega")
    stats = Counter()
    pairs = adj.align_disputes(ours, theirs, stats)
    assert [p[0] for p in pairs] == ["the", "quick", "brown", "fox"]
    assert stats["seam"] == 0


def test_short_blocks_are_never_second_guessed(vtb):
    ours = adj.tokens("chapter A the strike")
    theirs = adj.tokens("chapter Rasy the strike")
    stats = Counter()
    pairs = adj.align_disputes(ours, theirs, stats)
    assert pairs == [("A", "Rasy", 1, 1)]
    assert stats["seam"] == 0


def test_a_displaced_word_is_not_a_dispute(vtb):
    ours = adj.tokens("although the well-cultured man spoke although again")
    theirs = adj.tokens("although the although man spoke although again")
    stats = Counter()
    assert adj.align_disputes(ours, theirs, stats) == []
    assert stats["seam"] == 1


def test_a_truncation_survives_a_page_that_repeats_the_word(vtb):
    ours = adj.tokens("it had been said he would be there")
    theirs = adj.tokens("it had been said he would been there")
    stats = Counter()
    pairs = adj.align_disputes(ours, theirs, stats)
    assert pairs == [("be", "been", 6, 6)]
    assert stats["seam"] == 0


def test_a_folded_count_cannot_settle_a_case_shape_disagreement(vtb):
    v = adj.adjudicate_pair("AI", "Al", Counter({"al": 12}))
    assert v["winner"] is None and v["rung"] == "abstain"


def test_the_apparatus_still_wins_on_its_own_attestation(vtb):
    v = adj.adjudicate_pair("ff", "f", Counter({"ff": 5}))
    assert v == {"rung": "lexicon", "winner": "ff", "count": 5}


def test_two_acronyms_are_still_settled_by_the_book(vtb):
    v = adj.adjudicate_pair("USA", "USB", Counter({"usa": 9}))
    assert v["winner"] == "USA" and v["rung"] == "lexicon"


def test_surya_only_runs_finds_the_unmatched_sentence(vtb):
    from codicology.adjudicate import surya_only_runs
    s = ("The morning was cold . Invented words nobody witnessed here "
         "at all . The evening was warm .").split()
    t = "The morning was cold . The evening was warm .".split()
    frac, only, runs = surya_only_runs(s, t)
    assert only == 6 and len(runs) == 1
    words, n_only = runs[0]
    assert n_only == 6
    # the span is VERBATIM — interior short words ride along, so the text
    # is findable in the layer and deletable from the body
    assert words == ["Invented", "words", "nobody", "witnessed",
                     "here", "at", "all"]


def test_surya_only_ignores_disputed_words(vtb):
    from codicology.adjudicate import surya_only_runs
    s = "alpha beta gamma delta epsilon".split()
    t = "alpha bete gamma delta epsilon".split()
    frac, only, runs = surya_only_runs(s, t, skip_folds={"beta"})
    assert only == 0 and runs == []


def test_short_scatter_is_not_a_run(vtb):
    from codicology.adjudicate import surya_only_runs
    s = "one stray word here another there and more filler words done".split()
    t = "one word here another there and more filler words done".split()
    frac, only, runs = surya_only_runs(s, t)
    assert runs == []          # single unmatched word, below the run floor


def test_page_similarity_is_directional(vtb):
    from codicology.adjudicate import _page_similarity
    short = {"conquest", "northwest"}
    contents = {"conquest", "northwest", "chapter", "settlement",
                "americans", "index", "preface"}
    assert _page_similarity(short, contents) == 1.0   # book page explained
    assert _page_similarity(contents, short) < 0.3    # witness is not
    assert _page_similarity(set(), short) == 0.0


def test_run_verdict_bands(vtb):
    """0.8 greenlights, 0.3 sends word differences to the ladder, below
    it the crop shows unrelated ink; an empty read is silence, which ink
    must arbitrate; no crop at all stays advisory."""
    from codicology.adjudicate import _run_verdict
    run = "channel improvement required constant dredging work".split()
    assert _run_verdict(run, run) == "confirmed"
    assert _run_verdict(run, "channel improvement required constant "
                             "dredgmg work".split()) == "confirmed"
    assert _run_verdict(run, "channel improvement noise other".split()) \
        == "located"
    assert _run_verdict(run, "totally unrelated words here".split()) \
        == "advisory"
    assert _run_verdict(run, []) == "silent"
    assert _run_verdict(run, None) == "advisory"
