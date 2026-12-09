"""The classical witness is required, and its absence is never silent."""
import pytest
from codicology import switches
from codicology import witness as witness_mod


def test_the_witness_is_detected_by_the_binary_not_the_package(vtb, monkeypatch):
    monkeypatch.setattr(vtb.shutil, "which", lambda name: "/usr/bin/" + name)
    assert witness_mod.witness_available() is True
    monkeypatch.setattr(vtb.shutil, "which", lambda name: None)
    assert witness_mod.witness_available() is False


def test_a_missing_witness_yields_no_count_not_a_zero(vtb, monkeypatch, tmp_path):
    monkeypatch.setattr(vtb.shutil, "which", lambda name: None)
    page = str(tmp_path / "p.png")
    open(page, "wb").close()
    assert witness_mod._classical_word_count(page) is None


def test_unwitnessed_pages_are_counted(vtb):
    before = dict(switches.UNWITNESSED)
    switches.UNWITNESSED["fabrication"] += 1
    switches.UNWITNESSED["blank"] += 2
    try:
        assert switches.UNWITNESSED["fabrication"] == before["fabrication"] + 1
        assert switches.UNWITNESSED["blank"] == before["blank"] + 2
    finally:
        switches.UNWITNESSED.update(before)


def test_the_run_refuses_to_start_without_a_witness(vtb, monkeypatch):
    monkeypatch.setattr(vtb.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as e:
        vtb.main(["--pages-from", "/nonexistent.pdf", "--epub", "/tmp/x.epub"])
    msg = str(e.value)
    assert "tesseract" in msg
    assert "brew install tesseract" in msg, "the fix is not in the message"
    assert "--without-witness" in msg, "the escape hatch is not offered"


def test_the_escape_hatch_gets_past_the_gate(vtb, monkeypatch, capsys):
    monkeypatch.setattr(vtb.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as e:
        vtb.main(["--pages-from", "/nonexistent.pdf", "--epub", "/tmp/x.epub",
                  "--without-witness"])
    # it got past the witness gate and died on the missing source instead
    assert "PDF not found" in str(e.value)
    out = capsys.readouterr().out
    assert "WITHOUT a witness" in out


@pytest.mark.parametrize("name", ["easyocr", "paddleocr", "tesseract", "gcv",
                                  "nothing-at-all"])
def test_a_backend_that_is_not_surya_is_refused_by_name(vtb, name):
    with pytest.raises(SystemExit) as stop:
        vtb.load_backend(name, ["en"])
    assert f"no OCR backend called {name!r}" in str(stop.value)
    assert "Surya" in str(stop.value)


def test_the_command_line_offers_surya_and_nothing_else(vtb, capsys):
    assert sorted(vtb.OCR_BACKENDS) == ["surya"]
    with pytest.raises(SystemExit):
        vtb.main(["--pages-from", "book.pdf", "--epub", "book.epub",
                  "--ocr", "easyocr"])
    assert "invalid choice: 'easyocr'" in capsys.readouterr().err


def test_surya_is_not_warned_about(vtb, capsys, monkeypatch):
    class Fake:
        def __init__(self, langs):
            pass
    monkeypatch.setitem(vtb.OCR_BACKENDS, "surya", Fake)
    vtb.load_backend("surya", ["en"])
    assert capsys.readouterr().out == ""


def test_compare_survives_a_malformed_byte(vtb, tmp_path):
    import zipfile
    from codicology import compare
    p = tmp_path / "b.epub"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("EPUB/page_0000.xhtml",
                   b"<html><body><p>fine text</p></body></html>")
        z.writestr("EPUB/page_0001.xhtml",
                   b"<html><body><p>bro\xffken byte</p></body></html>")
    pages = compare.epub_pages(str(p))
    assert "fine" in pages[0][0]
    assert any("ken" in w or "bro" in w for w in pages[1][0])


def test_entities_read_the_same_through_compare_and_adjudicate(vtb, tmp_path):
    import zipfile
    from codicology import compare
    from codicology.adjudicate import epub_page_texts
    p = tmp_path / "b.epub"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("EPUB/page_0000.xhtml",
                   "<html><body><p>letters, &amp;c. by A &amp; B</p>"
                   "</body></html>")
    text = epub_page_texts(str(p))[0]
    assert "&c." in text and "amp" not in text
    body_words, _ = compare.epub_pages(str(p))[0]
    assert "amp" not in body_words and "letters" in body_words
