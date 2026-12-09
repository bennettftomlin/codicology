"""The guard against fabricated pages: loops and over-long readings are refused, real sparse pages survive."""
import numpy as np
import pytest
from PIL import Image
from codicology import witness as witness_mod


def _page(ink_rows=0, size=(600, 900)):
    img = Image.new("RGB", size, "white")
    px = img.load()
    for r in range(ink_rows):
        y = 120 + r * 20
        for x in range(80, 520):
            for dy in range(10):
                if y + dy < size[1]:
                    px[x, y + dy] = (25, 25, 25)
    return img


class FakeBackend:
    batch_size = 4
    name = "fake"
    langs = ["en"]

    def __init__(self, vtb, scripts):
        self.vtb, self.scripts, self.calls = vtb, list(scripts), 0

    def run_items(self, images):
        out = []
        for _ in images:
            text = self.scripts[min(self.calls, len(self.scripts) - 1)]
            self.calls += 1
            out.append([self.vtb.PageItem(html=f"<p>{text}</p>")] if text else [])
        return out


def test_a_looping_reading_is_refused_even_when_it_repeats_verbatim(vtb, tmp_path):
    loop = "The design step is then to determine the support strength " * 12
    p = str(tmp_path / "blank.png"); _page(ink_rows=0).save(p)
    be = FakeBackend(vtb, [loop])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [_page(ink_rows=0)], be, None)
    assert got[p] == []
    assert vtb._read_pages_resiliently.refused == [p]


def test_a_page_that_loops_differently_on_each_read_is_refused(vtb, tmp_path):
    p = str(tmp_path / "blank.png"); _page(ink_rows=0).save(p)
    be = FakeBackend(vtb, [
        "a very different set of paper was used in the study " * 14,
        "the conversion of a liquid into a solid is called conversion " * 14,
    ])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [_page(ink_rows=0)], be, None)
    assert got[p] == []
    assert vtb._read_pages_resiliently.refused == [p]


CHLORINE_TEST = (
    "CHECK THE RESIDUAL. Use the plastic test tube in the kit. Crush one OT "
    "tablet in the metal cap. Dump the resulting powder into the plastic test "
    "tube. Flush the tap from which you are going to take the sample. Fill "
    "test tube with water to bottom of the yellow band. Compare colors: if the "
    "water is at least as dark as the yellow band, proceed to step 6; if the "
    "water is lighter, more chlorine is needed. Repeat steps 1 through 5. "
    "WAIT 20 MORE MINUTES. Allow time for the chlorine residual to kill. "
    "Check residual again before drinking; if chlorine residual is less than "
    "5 ppm, repeat steps 1 through 5. ")
SPREAD = ("Concept: any water can be poured into a lister bag and made safe "
          "using chlorine ampules. Procedure: dissolve three ampules, using a "
          "canteen cup as a bowl, and pour into the lister bag. Stir the bag "
          "with a clean stick. Flush all the taps. Wait ten minutes. "
          + CHLORINE_TEST +
          "Concept: if the unit's field sanitation team tests the trailer and "
          "fails to find a measurable chlorine residual, the water in the "
          "trailer can be made safe using chlorine powder. Procedure: dissolve "
          "one spoonful, using a mess kit spoon and a canteen cup. Pour into "
          "the trailer and stir with a clean stick. Flush the trailer taps. "
          "Wait ten minutes. " + CHLORINE_TEST +
          "Remarks: the concept that any water can be made safe by "
          "chlorination is a misconception.")


def _no_layer_page(tmp_path, monkeypatch, vtb, witness):
    p = str(tmp_path / "spread.png"); _page(ink_rows=30).save(p)
    monkeypatch.setattr(witness_mod, "_classical_text", lambda path: witness)
    return p


def test_a_page_that_really_prints_its_text_twice_is_kept(vtb, tmp_path,
                                                           monkeypatch):
    assert vtb._repeated_six_gram_share(SPREAD) >= vtb.DEGENERATE_REP6, \
        "the loop rule alone must refuse this page, or the test proves nothing"
    noisy = SPREAD.replace("Dump", "Bump").replace("(", "{").replace("OT", "0T")
    p = _no_layer_page(tmp_path, monkeypatch, vtb, noisy)
    be = FakeBackend(vtb, [SPREAD])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [_page(ink_rows=30)], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_a_loop_the_witness_does_not_share_is_refused(vtb, tmp_path,
                                                      monkeypatch):
    words = SPREAD.split()
    loop = " ".join(words[:120] + words[108:120] * 20)
    p = _no_layer_page(tmp_path, monkeypatch, vtb, SPREAD)
    be = FakeBackend(vtb, [loop, loop])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [_page(ink_rows=30)], be, None)
    assert got[p] == [] and vtb._read_pages_resiliently.refused == [p]


def test_a_short_loop_hiding_among_real_repeats_is_refused(vtb, tmp_path,
                                                           monkeypatch):
    first = SPREAD.split(CHLORINE_TEST)[0] + CHLORINE_TEST
    loop = first + CHLORINE_TEST
    assert vtb._repeated_six_gram_share(loop) >= vtb.DEGENERATE_REP6
    ours, theirs = vtb._six_word_runs(loop), vtb._six_word_runs(SPREAD)
    assert all(c <= max(theirs[g], 1) for g, c in ours.items()), \
        "a copy in excess would let the excess test refuse it instead"
    assert not vtb._repeats_are_on_the_page(loop, SPREAD)
    p = _no_layer_page(tmp_path, monkeypatch, vtb, SPREAD)
    be = FakeBackend(vtb, [loop, loop])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [_page(ink_rows=30)], be, None)
    assert got[p] == [] and vtb._read_pages_resiliently.refused == [p]


def test_without_a_witness_a_repeating_page_stays_refused(vtb, tmp_path,
                                                          monkeypatch):
    p = _no_layer_page(tmp_path, monkeypatch, vtb, None)
    be = FakeBackend(vtb, [SPREAD, SPREAD])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [_page(ink_rows=30)], be, None)
    assert got[p] == [] and vtb._read_pages_resiliently.refused == [p]


def test_a_layer_that_can_testify_is_the_witness(vtb, tmp_path, monkeypatch):
    img = _page(ink_rows=30)
    p = _with_layer(tmp_path, img, SPREAD)
    monkeypatch.setattr(witness_mod, "_classical_text",
                        lambda path: pytest.fail("the layer was enough"))
    be = FakeBackend(vtb, [SPREAD])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_a_genuinely_sparse_page_is_kept(vtb, tmp_path):
    """Six words on a nearly empty page are exactly what an ink threshold would wrongly condemn."""
    img = _page(ink_rows=1)
    p = str(tmp_path / "parttitle.png"); img.save(p)
    be = FakeBackend(vtb, ["BOOK ONE THE STRUGGLE"])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert vtb._strip_tags(got[p][0].html) == "BOOK ONE THE STRUGGLE"
    assert vtb._read_pages_resiliently.refused == []


def test_a_dense_but_legitimate_page_is_kept(vtb, tmp_path):
    # entries that differ only by their numbers — the shape that looks like a
    # loop the moment digits are dropped from the tokens
    index = " ".join(f"{n}-MeO-DMT see under 4-MeO-MIPT #{n} Page {300 + n}"
                     for n in range(40))
    img = _page(ink_rows=30)
    p = str(tmp_path / "index.png"); img.save(p)
    be = FakeBackend(vtb, [index])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_a_slow_but_honest_second_look_can_rescue_a_page(vtb, tmp_path):
    img = _page(ink_rows=30)
    p = str(tmp_path / "page.png"); img.save(p)
    be = FakeBackend(vtb, ["the same words over and over " * 20,
                           "Altgeld returned to Chicago that spring and began "
                           "at once to prepare his answer to the newspapers."])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert "Altgeld" in vtb._strip_tags(got[p][0].html)
    assert vtb._read_pages_resiliently.refused == []


def test_ink_ignores_the_photographs_dark_border(vtb):
    img = Image.new("RGB", (600, 900), "white")
    px = img.load()
    for x in range(600):                       # heavy dark border
        for y in list(range(40)) + list(range(860, 900)):
            px[x, y] = (0, 0, 0)
    assert vtb._page_ink(img) < 0.02


def test_a_short_invention_on_a_near_blank_page_is_a_known_blind_spot(vtb, tmp_path):
    """Known limit: a few invented words on a near-empty page look like a few real ones."""
    img = _page(ink_rows=0)
    p = str(tmp_path / "blank.png"); img.save(p)
    be = FakeBackend(vtb, ["G. B. DELAMORE March 26, 1941"])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p], "short text on a blank page is currently kept"
    assert vtb._read_pages_resiliently.refused == []


@pytest.mark.parametrize("chars,ink_rows,kept,note", [
    (230, 1, True,  "a chapter's last two lines on a nearly blank page"),
    (254, 1, True,  "another carry-over stub"),
    (131, 1, True,  "a contents fragment"),
    (80,  1, True,  "a title page — purged by the first version of the guard"),
    (2666, 13, True, "TiHKAL's epilogue: dense text, faint page"),
    (2900, 2, True,  "a born-digital page: thin type, very low ink — the case "
                     "that made 276 false positives of an ink-rate rule"),
])
def test_real_pages_survive_regardless_of_their_ink(vtb, tmp_path, chars,
                                                    ink_rows, kept, note):
    img = _page(ink_rows=ink_rows)
    p = str(tmp_path / "sparse.png"); img.save(p)
    # varied prose, not a repeated sentence — a repeated fixture is itself a
    # loop, and the loop rule (correctly) fires on it before the rate rule
    # is ever consulted
    text = " ".join(f"word{i} came before word{i + 1} in sentence {i // 9}"
                    for i in range(200))[:chars]
    be = FakeBackend(vtb, [text])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert bool(got[p]) == kept, note


def _with_layer(tmp_path, img, layer_text):
    p = str(tmp_path / "page.png"); img.save(p)
    with open(p + ".layer.txt", "w") as fh:
        fh.write(layer_text)
    return p


def test_a_reading_contradicting_the_pages_own_layer_is_refused(vtb, tmp_path):
    img = _page(ink_rows=20)
    layer = ("Medical students also reported systematic sharing between older "
             "and younger students as part of a larger structure of mentoring "
             "across levels one student reported we have a different class "
             "each year so a student from the second year will choose someone "
             "from the first year a freshman who is just coming in to pass "
             "on materials tips exams and advice about professors courses "
             "readings libraries copies practices traditions obligations "
             "networks favors relationships responsibilities and expectations")
    fab = " ".join(f"Project {w} row{i} status{i} lead{i} date{i}"
                   for i, w in enumerate(
                       "Details Status Timeline Resources Progress Completion "
                       "Financials Alpha Beta Gamma Delta".split()))
    p = _with_layer(tmp_path, img, layer)
    be = FakeBackend(vtb, [fab, fab])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] == []
    assert vtb._read_pages_resiliently.refused == [p]


def test_a_clean_retry_rescues_a_layer_contradicted_page(vtb, tmp_path):
    img = _page(ink_rows=20)
    layer = ("Medical students also reported systematic sharing between older "
             "and younger students as part of a larger structure of mentoring "
             "across levels one student reported we have a different class "
             "each year so a student from the second year will choose someone "
             "from the first year a freshman who is just coming in to pass "
             "on materials tips exams and advice about professors courses "
             "readings libraries copies practices traditions obligations "
             "networks favors relationships responsibilities and expectations")
    fab = " ".join(f"Project {w} row{i} status{i} lead{i} date{i}"
                   for i, w in enumerate(
                       "Details Status Timeline Resources Progress Completion "
                       "Financials Alpha Beta Gamma Delta".split()))
    real = ("Medical students also reported systematic sharing between older "
            "and younger students, as part of a larger structure of mentoring "
            "across levels. One student reported that a student from the "
            "second year will choose a student from the first year to pass "
            "on materials, tips and exams for every course they had shared.")
    p = _with_layer(tmp_path, img, layer)
    be = FakeBackend(vtb, [fab, real])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert "Medical students" in vtb._strip_tags(got[p][0].html)
    assert vtb._read_pages_resiliently.refused == []


def test_a_garbled_scanner_layer_does_not_condemn_a_good_reading(vtb, tmp_path):
    img = _page(ink_rows=20)
    real = ("They had scattered and destroyed the Eries whose home was on the "
            "south shore of the lake that bears their name and the shrewd "
            "Frenchman assured him that he had missed his way entirely there")
    garbled = real.replace("shrewd", "shrew").replace("Eries", "fries") \
                  .replace("destroyed", "stroyed").replace("lake", "hke")
    p = _with_layer(tmp_path, img, garbled)
    be = FakeBackend(vtb, [real])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


KGK_CONTENTS = (
    "Contents Chapter Page 1. INTRODUCTION TO UNARMED COMBAT ..... 1 "
    "2. OFFENSIVE UNARMED COMBAT ..... 6 3. DEFENSIVE UNARMED COMBAT ..... 49 "
    "4. KNIFE ATTACK AND DEFENSE ..... 67 5. COMBAT USE OF THE HAND GUN ..... 97 "
    "6. COMBAT FIRING WITH SHOULDER WEAPONS .... 179 7. DISARMING ..... 190 "
    "8. PRISONER HANDLING AND CONTROL ..... 219 9. RAIDS AND ROOM COMBAT ..... 244 "
    "10. TRAINING TECHNIQUES AND COMBAT RANGES ... 273 "
    "11. ELEMENTARY FIELDCRAFT ..... 291 "
    "12. POLICE BATON AND MISCELLANEOUS WEAPONS AND TECHNIQUES ..... 298 "
    "13. CHEMICAL MUNITIONS FOR CONTROL OF MOBS AND INDIVIDUALS ..... 323 "
    "14. CIVIL DOMESTIC DISTURBANCES AND THEIR CONTROL ..... 363 "
    "15. COMMUNIST TACTICS AND STRATEGY IN DIRECTING MOB VIOLENCE ..... 371 "
    "16. THE PROFESSIONAL RIOT CONTROL UNIT ..... 389 INDEX ..... 417")
KGK_CONTENTS_LAYER = (
    "Contents\n(:lJflpter\n1.\n?..\n3.\n4.\n5.\n6.\n7.\nN.\nY.\n10.\n11.\n12.\n"
    "[3.\n1+\n15.\nI6.\nINT~O~UCTION -ro UNARM~~ COhIIIAT . . . . . . . . .\n"
    "OFYENSIVF, UNARNIF,L) CONIMT . . . . . . . . . . . . . .\n"
    "DIWENSIVK UNARMIW COMRAT . . . . . . . . . . . . . .\n"
    "l<~]~KArI”,\\c~Ax~DEI:t~s~ . . . . . . . . . . . . . . . . . .\n"
    "CokfBXrUsEoFTHEHAxDGux . . . . . . . . . . . . . .\n"
    "(hrmxr ~IRING \\vl”rI[ SIIOL’LIM?RIVICAPONS . . . .\n"
    "DISARNIING . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .\n"
    "PRISONER l-IANIII.INGANI)(:{)NII{OI. . . . . . . . . . . . . .\n"
    "l{AII)s ANI)R(M)31 COAlnj\\r . . . . . . . . . . . . . . . . . . . .\n"
    "“1’RAINIXG‘I”lK;llNlfJ1’lS /\\NO CO\\lRAT I{ AX(:F.!. . .\n"
    "E,LEAIi:XTARY Fllumwwr . . . . . . . . . . . . . . . . . . . .\n"
    "POLICE BATONA~II MISCELLANEOLISLVEAIWNSAND\n"
    "TECHNIQUES . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .\n"
    "crrltAllCALMUNI’IW)NSF ORc ONTROL OIJ MOBSAND\n"
    "lN~IvIDuALs . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .\n"
    "CIVIL DOAIESTKJ DISTURBANCES AW ‘l-IIEIJ{\n"
    "CONTROL . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .\n"
    "COAIAIUNIST TAcTlcS AN~Srl{AIFGY IN DIRIXTIN[i\n"
    "h40R VIOLENCE . . . . . . . . . . . . . . . . . . . . . . . . . . . .\n"
    "-rIll? lJl(OFltssloNAl,ltrl)l’” ~ON”lRol.” Uxrr . . . . . . . .\n"
    "INDEX. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .\n"
    "~t~ge\nI\n6\n49\n67\n97\nI79\n190\n229\n244\n273\n291\n298\n323\n363\n"
    "371\n389\n417\nxii")


def test_a_layer_that_mangles_whole_words_is_judged_by_its_letters(vtb, tmp_path):
    img = _page(ink_rows=20)
    p = _with_layer(tmp_path, img, KGK_CONTENTS_LAYER)
    words = set(vtb.re.findall(r"[a-z]{3,}", KGK_CONTENTS.lower()))
    layer = set(vtb.re.findall(r"[a-z]{3,}", KGK_CONTENTS_LAYER.lower()))
    assert len(words & layer) / len(words) < vtb.LAYER_MIN_OVERLAP, \
        "the word rule alone must refuse this page, or the test proves nothing"
    be = FakeBackend(vtb, [KGK_CONTENTS])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert "UNARMED COMBAT" in vtb._strip_tags(got[p][0].html)
    assert vtb._read_pages_resiliently.refused == []


def test_the_wrong_page_is_still_refused_against_a_mangled_layer(vtb, tmp_path):
    img = _page(ink_rows=20)
    reading = (
        "TAIL BONE BLOW A blow to the tail bone area, like the kick with the "
        "point of the toe, is dangerous. hand gives a sharp-edged effect, "
        "causing a break, fracture or concussion. The force is expended on a "
        "relatively small area. When applied to the area around the neck, the "
        "cords on either side of the back of the neck, the base of the skull, "
        "the sides of the neck, the windpipe area just below the Adam's apple, "
        "the bridge of the nose, the kidneys, and the SIDL OF NECK BLOW A blow "
        "to the side of the neck will hit vital nerves and the carotid artery, "
        "causing a knock-out. COLLAR BONE BLOW A downward blow, like the blow "
        "of a police baton, will fracture the collar bone and incapacitate "
        "the opponent.")
    next_layer = (
        "() b’k’1:s s I \\’ l;, u N ,\\ It Al E 1) c [) Al n .i ‘r 27\n"
        "end of the spine—this type of blrr~v IMs a devastating effect.\n"
        "The bones of the forearm, the collnr bol~c, the end of the\n"
        "chin, and the wrist area \\vill frncture WIICII subjcctcd to such\n"
        "a blow. It should be dclivcrerl \\vith the ellro\\v l)cnt, utilizing\n"
        "body force by n chopping motion. chopping is ilnportant\n"
        "becnuse it tends to localize tllc force of the blow even more\n"
        "I\\’l{Is”l” ()[{ BICEPS Br40\\v\n"
        "A slxuy chojq~il]g MOIV to the \\vrist or forcortn will (Irtctl ca,]se a\n"
        "frO~tllI’c. l~Cli!’CrCd to rllL> lIIIISCICS [If thC biCCpS, it ivill "
        "c211sc tllcnl\nro crflmp.\nBRIDGE OF NOSE IILO\\V\n"
        "This blow will crush the most dclicmc bones of the facisl structure.\n"
        "Delivered at rhc bridge of the nose, where the brow and nose join,\n"
        "it will cause concussion. Cerebral hctnorrhage is a possibility.")
    assert vtb._layer_alignment(reading, next_layer) < vtb.LAYER_MIN_ALIGNED
    p = _with_layer(tmp_path, img, next_layer)
    be = FakeBackend(vtb, [reading, reading])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] == []
    assert vtb._read_pages_resiliently.refused == [p]


def test_letter_alignment_counts_only_runs_in_order(vtb):
    assert vtb._layer_alignment("abcdefgh", "abcdefgh") == 1.0
    # the same letters scrambled share no run of four
    assert vtb._layer_alignment("abcdefgh", "hgfedcba") == 0.0
    assert vtb._layer_alignment("", "anything") == 0.0
    # case, spacing and punctuation are the layer's noise, not its letters
    assert vtb._layer_alignment("Unarmed Combat", "UN-ARMED, combat!") == 1.0


def test_short_readings_are_not_judged_against_the_layer(vtb, tmp_path):
    img = _page(ink_rows=1)
    p = _with_layer(tmp_path, img, "384 TIHKAL — The Continuation Epilogue")
    be = FakeBackend(vtb, ["Epilogue"])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_no_layer_sidecar_means_no_judgement(vtb, tmp_path):
    img = _page(ink_rows=20)
    p = str(tmp_path / "photo.png"); img.save(p)
    text = " ".join(f"word{i} follows word{i+1} in line {i//8}"
                    for i in range(80))
    be = FakeBackend(vtb, [text])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_classical_silence_plus_unstable_reads_refuses_a_photo_page(vtb, tmp_path, monkeypatch):
    img = _page(ink_rows=0)
    p = str(tmp_path / "photo.png"); img.save(p)
    monkeypatch.setattr(witness_mod, "_classical_word_count", lambda _: 0)
    a = " ".join(f"alpha{i} beta{i} gamma{i} delta{i}" for i in range(30))
    b = " ".join(f"omega{i} sigma{i} theta{i} lambda{i}" for i in range(30))
    be = FakeBackend(vtb, [a, b])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] == []
    assert vtb._read_pages_resiliently.refused == [p]


def test_classical_silence_with_stable_reads_keeps_the_page(vtb, tmp_path, monkeypatch):
    img = _page(ink_rows=20)
    p = str(tmp_path / "photo.png"); img.save(p)
    monkeypatch.setattr(witness_mod, "_classical_word_count", lambda _: 0)
    text = " ".join(f"word{i} follows word{i+1} in line {i//8}" for i in range(80))
    be = FakeBackend(vtb, [text, text])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_classical_witness_not_consulted_when_a_layer_exists(vtb, tmp_path, monkeypatch):
    img = _page(ink_rows=20)
    layer = " ".join(f"word{i} follows word{i+1} in line {i//8}" for i in range(80))
    p = _with_layer(tmp_path, img, layer)
    def boom(_): raise AssertionError("classical witness consulted despite layer")
    monkeypatch.setattr(witness_mod, "_classical_word_count", boom)
    be = FakeBackend(vtb, [layer])
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p]


def test_missing_tesseract_binary_means_no_judgement(vtb, tmp_path, monkeypatch):
    img = _page(ink_rows=0)
    p = str(tmp_path / "photo.png"); img.save(p)
    monkeypatch.setattr(witness_mod, "_classical_word_count", lambda _: None)
    text = " ".join(f"word{i} and word{i+1} met in line {i//8}" for i in range(60))
    be = FakeBackend(vtb, [text])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_a_broken_three_word_layer_cannot_condemn_a_rich_real_reading(vtb, tmp_path, monkeypatch):
    img = _page(ink_rows=20)
    p = _with_layer(tmp_path, img, "how many zeros")
    monkeypatch.setattr(witness_mod, "_classical_word_count", lambda _: 250)
    text = " ".join(f"factoid{i} zillion{i} trillion{i} degrees{i}"
                    for i in range(30))
    be = FakeBackend(vtb, [text])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] and vtb._read_pages_resiliently.refused == []


def test_a_sparse_layer_page_falls_through_to_the_classical_witness(vtb, tmp_path, monkeypatch):
    img = _page(ink_rows=1)
    p = _with_layer(tmp_path, img, "384 TIHKAL — The Continuation Epilogue")
    monkeypatch.setattr(witness_mod, "_classical_word_count", lambda _: 4)
    a = " ".join(f"continuation{i} paper{i} dense{i} list{i}" for i in range(25))
    b = " ".join(f"different{i} story{i} entirely{i} here{i}" for i in range(25))
    be = FakeBackend(vtb, [a, b])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] == []
    assert vtb._read_pages_resiliently.refused == [p]


def test_a_refused_native_page_is_restored_from_its_own_text(vtb, tmp_path):
    img = _page(ink_rows=20)
    p = str(tmp_path / "page_0000.jpg"); img.save(p)
    with open(p + ".layer.txt", "w") as fh:
        fh.write("Saylor URL: http://www.saylor.org/books Saylor.org\n99\n"
                 "1. Approximately what percentage of growth was due to "
                 "increases in quantities of factors of production?")
    open(p + ".native", "w").close()
    loop = "the elasticity of the demand of the elasticity " * 14
    be = FakeBackend(vtb, [loop, loop])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    text = vtb._strip_tags(got[p][0].html)
    assert "percentage of growth" in text
    assert "Saylor" not in text and not text.startswith("99")
    assert vtb._read_pages_resiliently.refused == []


def test_a_refused_scan_page_still_stays_unread(vtb, tmp_path):
    img = _page(ink_rows=0)
    p = str(tmp_path / "page_0000.jpg"); img.save(p)
    loop = "the county of the contrary is as follows " * 14
    be = FakeBackend(vtb, [loop, loop])
    vtb._read_pages_resiliently.refused = []
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] == []
    assert vtb._read_pages_resiliently.refused == [p]


def test_an_empty_read_of_a_native_page_restores_its_text(vtb, tmp_path):
    img = _page(ink_rows=6)
    p = str(tmp_path / "page_0000.jpg"); img.save(p)
    with open(p + ".layer.txt", "w") as fh:
        fh.write("Saylor URL: http://www.saylor.org/books Saylor.org\n621\n"
                 "4. At a minimum daily wage of $200 per day, how many "
                 "dishwashers will be employed at the restaurant?")
    open(p + ".native", "w").close()
    be = FakeBackend(vtb, ["", ""])
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert "dishwashers" in vtb._strip_tags(got[p][0].html)


def test_an_empty_read_of_a_blank_native_page_stays_blank(vtb, tmp_path):
    img = _page(ink_rows=6)
    p = str(tmp_path / "page_0000.jpg"); img.save(p)
    with open(p + ".layer.txt", "w") as fh:
        fh.write("Saylor URL: http://www.saylor.org/books Saylor.org\n266")
    open(p + ".native", "w").close()
    be = FakeBackend(vtb, ["", ""])
    got = vtb._read_pages_resiliently([p], [img], be, None)
    assert got[p] == []


def test_a_page_read_as_empty_but_readable_is_not_dropped_as_blank(vtb, monkeypatch):
    counts = {"/tmp/real.jpg": 40, "/tmp/leaf.jpg": 0, "/tmp/showthrough.jpg": 4}
    monkeypatch.setattr(witness_mod, "_classical_word_count",
                        lambda p, min_len=2: counts[p])
    paths = ["/tmp/real.jpg", "/tmp/leaf.jpg", "/tmp/showthrough.jpg"]
    blank = {0, 1, 2}
    keep = {i for i in blank
            if (n := witness_mod._classical_word_count(paths[i], min_len=3)) and n >= 10}
    assert keep == {0}, "only the page with real text survives the drop"


def test_a_picture_page_is_content_and_gets_cached(vtb, tmp_path):
    import numpy as np, cv2
    from PIL import Image
    img = np.full((400, 300, 3), 255, np.uint8)
    cv2.rectangle(img, (30, 40), (270, 360), (20,) * 3, -1)
    p = tmp_path / "plate.png"
    cv2.imwrite(str(p), img)

    class PlateBackend:
        batch_size = 1
        name = "fake"
        langs = ["en"]
        calls = 0

        def run_items(self, images):
            PlateBackend.calls += 1
            return [[vtb.PageItem(html="", figure=Image.open(str(p)))]]

    class Cache:
        def __init__(self):
            self.stored = {}

        def get(self, path):
            return None

        def put(self, path, items):
            self.stored[path] = items

    cache = Cache()
    out = vtb._read_pages_resiliently([str(p)], [Image.open(str(p))],
                                      PlateBackend(), cache)
    assert str(p) in cache.stored, "a picture page must be cached"
    assert PlateBackend.calls == 1, "and must not be retried as a failed read"
    assert out[str(p)], "the picture survives the read"


class _Surya:
    batch_size = 4
    name = "surya"
    langs = ["en"]

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def run_items(self, images):
        self.calls += 1
        return [self.reply for _ in images]


def test_a_backend_that_reads_nothing_is_caught_before_it_blanks_a_book(vtb):
    why = vtb.warm_backend(_Surya([]))
    assert why and "nothing" in why


def test_a_backend_that_reads_the_probe_passes(vtb):
    ok = _Surya([vtb.PageItem(html="<p>codicology doctor reads this page, "
                                   "the quick brown fox</p>")])
    assert vtb.warm_backend(ok) is None


def test_a_backend_answering_gibberish_is_caught(vtb):
    why = vtb.warm_backend(_Surya([vtb.PageItem(html="<p>zzz qqq</p>")]))
    assert why and "zzz" in why


def test_other_backends_are_not_probed(vtb):
    class Fake:
        batch_size = 1
        name = "fake"
        langs = ["en"]
        calls = 0

        def run_items(self, images):
            Fake.calls += 1
            return [[]]
    assert vtb.warm_backend(Fake()) is None
    assert Fake.calls == 0, "a non-surya backend must not be probed at all"


def test_a_mislabelled_notes_heading_is_demoted_to_the_body(vtb, capsys):
    items = [
        vtb.PageItem(html="<h2>FOOTNOTES</h2>", is_furniture=True),
        vtb.PageItem(html="<p>Chapter III</p>"),
        vtb.PageItem(html="<li>1. Lippincott, p. 632.</li>"),
    ]
    out = vtb.demote_mislabelled_heads(items, "p53")
    assert not out[0].is_furniture
    assert "kept in the body" in capsys.readouterr().out


def test_without_entries_the_heading_stays_furniture(vtb):
    items = [
        vtb.PageItem(html="<h2>NOTES</h2>", is_furniture=True),
        vtb.PageItem(html="<p>...continuation of entry twelve...</p>"),
    ]
    out = vtb.demote_mislabelled_heads(items, "p54")
    assert out[0].is_furniture


def test_wordy_furniture_is_reported_not_silently_lost(vtb, capsys):
    items = [
        vtb.PageItem(html="<p>The quick brown fox jumps over the lazy "
                          "sleeping dog tonight</p>", is_furniture=True),
    ]
    out = vtb.demote_mislabelled_heads(items, "p9")
    assert out[0].is_furniture
    assert "full line of text" in capsys.readouterr().out


def test_form_blocks_stay_out_of_the_body(vtb):
    items = [
        vtb.PageItem(html="<p>Real prose about the county.</p>", label="Text"),
        vtb.PageItem(html="<p>1. PLACE OF DEATH STATE OF TEXAS Brooks</p>",
                     label="Form"),
        vtb.PageItem(html="<p>More prose.</p>", label="Text"),
    ]
    out, n = vtb.route_form_blocks(items)
    assert n == 1
    assert [it.html for it in out] == ["<p>Real prose about the county.</p>",
                                       "<p>More prose.</p>"]


def test_a_form_carrying_a_figure_keeps_the_figure(vtb):
    from PIL import Image
    fig = Image.new("RGB", (40, 40), "white")
    items = [vtb.PageItem(figure=fig, label="Form")]
    out, n = vtb.route_form_blocks(items)
    assert n == 0 and out[0].figure is fig


# a restore is shipped, never kept


class _DeadServer:
    name = "surya"

    def run_items(self, images):
        return [[] for _ in images]


class _CannotReadThisPage(_DeadServer):
    def run_items(self, images):
        from codicology.doctor import _TEST_LINES
        from codicology import pipeline
        return [[pipeline.PageItem(html=f"<p>{' '.join(_TEST_LINES)}</p>")]
                if im.size == (1400, 500) else [] for im in images]


def _native_page(tmp_path, name, text):
    import numpy as np
    from PIL import Image
    path = str(tmp_path / name)
    # inked paper: the restore only applies to a page that HAS something on
    # it, so a flat grey rectangle would skip the branch under test
    page = np.full((300, 220, 3), 240, np.uint8)
    for row in range(20, 280, 18):
        page[row:row + 7, 20:200] = 30
    Image.fromarray(page).save(path)
    open(path + ".native", "w").close()
    with open(path + ".layer.txt", "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def test_a_restored_page_is_never_cached(vtb, tmp_path):
    from PIL import Image
    text = ("The question of racial classification in the colonial period "
            "has occupied historians since the archives were opened, and "
            "the categories themselves shifted with every census taken "
            "between eighteen forty and nineteen twelve, which makes any "
            "single figure a statement about its compilers as much as "
            "about the population they were counting.")
    path = _native_page(tmp_path, "page_0000.png", text)

    class Cache:
        def __init__(self): self.kept = []
        def put(self, p, items): self.kept.append(p)

    cache = Cache()
    vtb._read_pages_resiliently.restored = []
    vtb._read_pages_resiliently.silent.clear()
    out = vtb._read_pages_resiliently(
        [path], [Image.open(path)], _CannotReadThisPage(), cache)
    assert out[path], "the page must still ship, restored"
    assert "<p>" in out[path][0].html
    assert cache.kept == [], "a restore was written to the cache"
    assert vtb._read_pages_resiliently.restored == [path]


def test_a_server_that_has_stopped_restores_nothing(vtb, tmp_path):
    from PIL import Image
    path = _native_page(tmp_path, "page_0000.png",
                        "A page of the publisher's own words, " * 6)

    class Cache:
        saved = 0
        def put(self, p, items): raise AssertionError("nothing to keep")
        def save(self): self.saved += 1

    cache = Cache()
    vtb._read_pages_resiliently.silent.clear()
    with pytest.raises(SystemExit) as stop:
        vtb._read_pages_resiliently(
            [path], [Image.open(path)], _DeadServer(), cache)
    assert "has stopped reading" in str(stop.value)
    assert cache.saved == 1, "what was read before is kept"
    vtb._read_pages_resiliently.silent.clear()


def test_a_real_reading_is_still_cached(vtb, tmp_path):
    from PIL import Image
    path = _native_page(tmp_path, "page_0001.png", "Some layer text here now.")

    class Reader:
        name = "surya"
        def run_items(self, images):
            return [[vtb.PageItem(html="<h1>A Chapter</h1>"),
                     vtb.PageItem(html="<p>Real prose the reader found.</p>")]
                    for _ in images]

    class Cache:
        def __init__(self): self.kept = []
        def put(self, p, items): self.kept.append(p)

    cache = Cache()
    vtb._read_pages_resiliently.restored = []
    vtb._read_pages_resiliently([path], [Image.open(path)], Reader(), cache)
    assert cache.kept == [path]
    assert vtb._read_pages_resiliently.restored == []


def test_a_refused_page_is_remembered_and_served_without_the_reader(vtb, tmp_path):
    from PIL import Image
    text = ("Index entries for the chapter on utopian thought and the "
            "modern state, with the names of the reformers and the dates "
            "of their principal works, gathered from the whole of the book "
            "and arranged in the order a reader would look for them first.")
    path = _native_page(tmp_path, "page_0160.png", text)
    loop = "The design step is then to determine the support strength " * 12
    cache_file = str(tmp_path / "book.ocr.gz")
    cache = vtb.OCRCache(cache_file, "fake", ["en"])
    vtb._read_pages_resiliently.restored = []
    vtb._read_pages_resiliently.refused = []
    first = vtb._read_pages_resiliently([path], [Image.open(path)],
                                        FakeBackend(vtb, [loop]), cache)
    assert "utopian thought" in first[path][0].html
    cache.save()

    again = vtb.OCRCache(cache_file, "fake", ["en"])
    served = again.get(path)
    assert served is not None, "the outcome was not kept"
    assert [it.html for it in served] == [it.html for it in first[path]]
    assert again.layer_served == ["page_0160.png"]


def test_an_empty_read_is_still_not_remembered(vtb, tmp_path):
    from PIL import Image
    path = _native_page(tmp_path, "page_0000.png", "A page of the publisher's own words, " * 6)
    cache_file = str(tmp_path / "book.ocr.gz")
    cache = vtb.OCRCache(cache_file, "fake", ["en"])
    vtb._read_pages_resiliently.restored = []
    vtb._read_pages_resiliently.silent.clear()
    vtb._read_pages_resiliently([path], [Image.open(path)], _CannotReadThisPage(), cache)
    assert cache.get(path) is None


def test_a_layer_that_is_not_language_is_no_witness(vtb, tmp_path):
    from codicology.guards import _layer_speaks, _contradicts_layer, _native_layer_body
    shifted = ("WDNH WKLV PRPHQW WR WKLQN DERXW PDNLQJ D GRQDWLRQ WR SXQFWXP "
               "ERRNV DQ LQGHSHQGHQW QRQ SURÀW SUHVV ,I \\RX·UH UHDGLQJ WKH H ERRN ") * 3
    assert not _layer_speaks(shifted)
    assert _layer_speaks("Bibliothèque nationale, Assemblée générale du peuple dans "
                         "les années soixante pour les étudiants de la ville")
    path = _native_page(tmp_path, "page_0003.png", shifted)
    reading = [vtb.PageItem(html="<p>" + "Before you start to read this book, take this "
                            "moment to think about making a donation to punctum books. " * 3 + "</p>")]
    assert _contradicts_layer(reading, path) is None
    assert _native_layer_body(path) is None
