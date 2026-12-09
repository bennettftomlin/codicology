"""Where the readers disagree, and what settles it.

This module never changes a book. It reads a built EPUB beside its source,
reads the pages again with the witnesses, and emits the dispute record: every
word the engines could not agree on, what each read, and which rung of the
ladder settled it, or that none could. The record is for a human, not an
automation queue.

The ladder:

    fold        hyphenation and diacritics are policy, not disagreement
    lexicon     the book's own vocabulary: a word every engine agreed on
                elsewhere, often enough, is a word of this book
    dictionary  a non-word loses to a word; two non-words abstain. The
                scholarly apparatus (ff., op. cit.) counts as words
    vision      Apple Vision rereads the page, language correction off. The
                source's embedded text layer holds no vote
    second      the second reader (second.py), where installed. It and Vision
                count as readers: one with a view makes two against one, the
                two on opposite sides stays open. A lexicon or dictionary
                verdict it reads the other way is withdrawn and left open
    abstain     recorded, never guessed

Each dispute row also records the ink's box from the same TSV read that gave
the reading, plus a crop box that follows a word or phrase across the wrap;
the review sheet crops from these rather than relocating words at a render
the engine may read differently.
"""
import contextlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter

import regex

# ── folding: policy differences are not disputes ─────────────────────────────

_TYPO = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", "ﬁ": "fi", "ﬂ": "fl",
                       # the rest of the printer's ligatures
                       "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})

# A line-break hyphen joins two halves of a word. The first half may end on
# a combining mark (plē- written e + U+0304), which is no \w.
_LINE_BREAK = r"([\w\u0300-\u036f])-\s*\n\s*(\w)"


def fold_text(text: str) -> str:
    """Join line-break hyphenation; nothing else touches the words."""
    t = (text or "").translate(_TYPO)
    return re.sub(_LINE_BREAK, r"\1\2", t)


def fold_word(w: str) -> str:
    """One word's comparison form: lowercase, hyphens out, diacritics off.
    Diacritics fold for comparison only; what ships is unchanged."""
    w = w.translate(_TYPO).lower().replace("-", "").replace("'", "")
    return "".join(c for c in unicodedata.normalize("NFD", w)
                   if unicodedata.category(c) != "Mn")


# ── what a word is ───────────────────────────────────────────────────────────
#
# A letter, then letters, combining marks, apostrophes and hyphens. A dispute
# record and a decisions file are addressed in tokens, so each says which
# generation of the pattern it was made under (`tokens`), and anything made
# under the old Latin-1 pattern is read with it (tokens_as).
TOKENS = 2
_WORD_LATIN1 = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ][A-Za-zÀ-ÖØ-öø-ÿŒœ'’\-]*")
_WORD_ANY = regex.compile(r"\p{L}[\p{L}\p{M}'’\-]*")


class _Words:
    """The word pattern in force. One object, so that every module holding
    it follows a change of generation together."""

    def __init__(self, pattern) -> None:
        self.pattern = pattern

    def findall(self, text: str) -> list:
        return self.pattern.findall(text)

    def finditer(self, text: str):
        return self.pattern.finditer(text)

    def fullmatch(self, text: str):
        return self.pattern.fullmatch(text)


WORD = _Words(_WORD_ANY)


@contextlib.contextmanager
def tokens_as(generation):
    """Tokenise as a record or decisions file of `generation` was made:
    its `tokens` value, None for one from before there was such a thing."""
    was = WORD.pattern
    WORD.pattern = _WORD_ANY if generation == TOKENS else _WORD_LATIN1
    try:
        yield
    finally:
        WORD.pattern = was


def tokens(text: str) -> list:
    return WORD.findall(fold_text(text))


# ── where a word stands on its page ──────────────────────────────────────────
#
# A dispute's address is its place in the page's token stream: the ordinal
# among the page's instances of the same token plus the neighbours either
# side. The appliers find the site through page_tokens(), which makes the
# SAME stream from a page's xhtml: one tokeniser on both sides is the point.

SITE_CONTEXT = 4        # neighbours recorded either side of a disputed word


def site_address(toks: list, i: int) -> dict:
    """The address of toks[i] within its page."""
    return {"occurrence": toks[:i].count(toks[i]),
            "before": toks[max(0, i - SITE_CONTEXT):i],
            "after": toks[i + 1:i + 1 + SITE_CONTEXT]}


def body_span(xhtml: str) -> tuple:
    """The stretch of a page file the readers are shown: after the first
    <body…>, before the first </body> that follows. A bare fragment is all
    body."""
    m = re.match(r".*?<body[^>]*>", xhtml, flags=re.S)
    lo = m.end() if m else 0
    hi = xhtml.find("</body>", lo)
    return lo, (hi if hi >= 0 else len(xhtml))


# Any "<...>" is markup here, on purpose: a bare "<" cannot stand in XHTML,
# and the loose pattern keeps a rewritten word from ever making a tag.
_TAG = re.compile(r"<[^>]+>")
# html.unescape's own notion of a character reference; text_view expands
# them one at a time to keep each character's source
_CHARREF = re.compile(r"&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?"
                      r"|[^\t\n\f <&#;]{1,32};?)")


def text_view(body: str) -> tuple:
    """A page body as the readers see it, and where each character came
    from: (text, starts, ends, markup).

    text is character for character what epub_page_texts returns — every
    tag one space, every entity unescaped. text[k] was read from
    body[starts[k]:ends[k]]; markup[k] is set where that source was a tag
    rather than text."""
    chars, starts, ends, markup = [], [], [], bytearray()

    def plain(lo, hi):
        chars.extend(body[lo:hi])
        starts.extend(range(lo, hi))
        ends.extend(range(lo + 1, hi + 1))
        markup.extend(bytes(hi - lo))

    def text(lo, hi):
        at = lo
        for m in _CHARREF.finditer(body, lo, hi):
            got = html.unescape(m.group())
            if got == m.group():
                continue                    # not a reference after all
            plain(at, m.start())
            chars.extend(got)
            starts.extend([m.start()] * len(got))
            ends.extend([m.end()] * len(got))
            markup.extend(bytes(len(got)))
            at = m.end()
        plain(at, hi)

    at = 0
    for m in _TAG.finditer(body):
        text(at, m.start())
        chars.append(" ")
        starts.append(m.start())
        ends.append(m.end())
        markup.append(1)
        at = m.end()
    text(at, len(body))
    return "".join(chars), starts, ends, markup


def _fold_map(text: str) -> tuple:
    """fold_text(text), and for each character of it the index in `text`
    it came from."""
    out, src = [], []
    for k, ch in enumerate(text):
        for c in _TYPO.get(ord(ch), ch):
            out.append(c)
            src.append(k)
    t = "".join(out)
    kept, idx, at = [], [], 0
    for m in re.finditer(_LINE_BREAK, t):
        kept.append(t[at:m.end(1)])
        idx.extend(src[at:m.end(1)])
        at = m.start(2)
    kept.append(t[at:])
    idx.extend(src[at:])
    return "".join(kept), idx


def page_words(body: str) -> tuple:
    """The page as the adjudicator reads it — (folded text, words) — each
    word (token, start, end, at): the span of `body` it was read from and
    its offset in the folded text.

    The span is None where the word cannot be rewritten in place (it
    straddles markup, or shares an entity with a neighbour). Such a word
    still counts."""
    text, starts, ends, markup = text_view(body)
    folded, idx = _fold_map(text)
    out = []
    for m in WORD.finditer(folded):
        v0, v1 = idx[m.start()], idx[m.end() - 1] + 1
        lo, hi = starts[v0], ends[v1 - 1]
        whole = (not any(markup[v0:v1])
                 and (v0 == 0 or ends[v0 - 1] <= lo)
                 and (v1 == len(text) or starts[v1] >= hi))
        out.append((m.group(), lo, hi, m.start()) if whole
                   else (m.group(), None, None, m.start()))
    return folded, out


# tags that change the type a word is set in without ending the word
_INLINE_TAG = re.compile(r"</?(?:a|abbr|b|cite|em|i|small|span|strong|sub"
                         r"|sup|u)\b[^>]*>", re.I)
STRUCK = "\x00"


def hard_view(body: str) -> str:
    """page_words' folded text, character for character, with the space
    of every inline tag struck out (STRUCK): what the page prints hard
    against what. "[α]<sub>D</sub>" is one printed expression."""
    text, starts, ends, markup = text_view(body)
    folded, idx = _fold_map(text)
    return "".join(
        STRUCK if markup[v] and _INLINE_TAG.fullmatch(body, starts[v], ends[v])
        else ch for ch, v in zip(folded, idx))


def page_tokens(body: str) -> list:
    """The page's words exactly as tokens() counts them, each with the
    span of `body` it was read from: (token, start, end)."""
    return [w[:3] for w in page_words(body)[1]]


# ── the readers ──────────────────────────────────────────────────────────────

# A reading that failed is None, never an empty page: an empty page would
# leave every word unwitnessed and raise no dispute.
def read_tesseract(png: str) -> "str | None":
    try:
        r = subprocess.run(["tesseract", png, "stdout", "--psm", "3"],
                           capture_output=True, text=True, timeout=180)
    except Exception:
        return None
    return r.stdout if r.returncode == 0 else None


def read_tesseract_tsv(png: str) -> "str | None":
    try:
        r = subprocess.run(["tesseract", png, "stdout", "--psm", "3", "tsv"],
                           capture_output=True, text=True, timeout=180)
    except Exception:
        return None
    return r.stdout if r.returncode == 0 else None


def _tesseract_present() -> bool:
    return shutil.which("tesseract") is not None


# How many pages tesseract reads at once (one process each).
TESS_WORKERS = 8


def _union(a: tuple, b: tuple) -> tuple:
    return (min(a[0], b[0]), min(a[1], b[1]),
            max(a[0] + a[2], b[0] + b[2]) - min(a[0], b[0]),
            max(a[1] + a[3], b[1] + b[3]) - min(a[1], b[1]))


def _tsv_tokens(tsv: str, width: int, height: int) -> tuple:
    """tesseract's TSV as a token stream with two normalized boxes per token.

    box is the token's own ink. cbox is the box a crop should show: a
    hyphen-joined token unions its fragments, and a token at a line edge
    takes the neighbouring line's tail or head along."""
    lines, cur_key, cur = [], None, []
    for f in (l.split("\t") for l in tsv.splitlines()[1:]):
        if len(f) == 12 and f[11].strip():
            key = (f[1], f[2], f[3], f[4])
            if key != cur_key:
                if cur:
                    lines.append(cur)
                cur_key, cur = key, []
            cur.append((int(f[6]), int(f[7]), int(f[8]), int(f[9]),
                        f[11].translate(_TYPO)))
    if cur:
        lines.append(cur)
    flat = []
    for li, words in enumerate(lines):
        for wi, (x, y, w, h, raw) in enumerate(words):
            joins = (wi == len(words) - 1 and li + 1 < len(lines)
                     and len(raw) >= 2 and raw.endswith("-")
                     and raw[-2].isalnum()
                     and lines[li + 1][0][4][:1].isalnum())
            flat.append([raw, (x, y, w, h), joins,
                         li, wi == 0, wi == len(words) - 1])
    toks, boxes, cboxes = [], [], []
    i = 0
    while i < len(flat):
        raw, box, joins, li, first, last = flat[i]
        joined = False
        while joins and i + 1 < len(flat):
            nxt = flat[i + 1]
            raw = raw[:-1] + nxt[0]
            box = _union(box, nxt[1])
            joins = nxt[2]
            joined = True
            i += 1
        cbox = box
        if not joined:
            # context flows across the wrap; only a vertically near
            # neighbour qualifies, since the next entry in TSV order can be
            # a distant block
            near = 3 * max(box[3], 1)
            if first and li > 0:
                prev = lines[li - 1][-1][:4]
                if abs(prev[1] - box[1]) <= near:
                    cbox = _union(cbox, prev)
            if last and li + 1 < len(lines):
                nxt_w = lines[li + 1][0][:4]
                if abs(nxt_w[1] - box[1]) <= near:
                    cbox = _union(cbox, nxt_w)
        for t in WORD.findall(raw):
            toks.append(t)
            boxes.append([box[0] / width, box[1] / height,
                          (box[0] + box[2]) / width,
                          (box[1] + box[3]) / height])
            cboxes.append([cbox[0] / width, cbox[1] / height,
                           (cbox[0] + cbox[2]) / width,
                           (cbox[1] + cbox[3]) / height])
        i += 1
    return toks, boxes, cboxes


def read_vision(png: str) -> "str | None":
    """Apple Vision, language correction OFF: a dictionary must not vote
    here, it mangles the proper nouns disputes live on."""
    try:
        import Quartz
        import Vision
    except ImportError:
        return None
    url = Quartz.CFURLCreateWithFileSystemPath(
        None, png, Quartz.kCFURLPOSIXPathStyle, False)
    src = Quartz.CGImageSourceCreateWithURL(url, None)
    if src is None:
        return None
    img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
        img, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(False)
    ok, _ = handler.performRequests_error_([req], None)
    if not ok:
        return None
    return "\n".join(str(o.topCandidates_(1)[0].string())
                     for o in (req.results() or []) if o.topCandidates_(1))


# ── the ladder ───────────────────────────────────────────────────────────────

try:
    with open("/usr/share/dict/words") as _fh:
        _DICT = {w.strip().lower() for w in _fh}
except OSError:
    _DICT = set()


# The scholarly apparatus is lexical: without this the dictionary crowns
# 'f' over 'ff' (242ff.) and 'of' over 'op' (op. cit.).
APPARATUS = {
    "f", "ff", "op", "cit", "ibid", "cf", "pp", "seq", "vol", "vols",
    "ed", "eds", "ch", "chs", "et", "al", "fig", "figs", "fol", "fols",
    "no", "nos", "viz", "cp", "passim", "supra", "infra", "sic", "esp",
    "repr", "rev", "trans",
}


def _acronym(w: str) -> bool:
    """All-caps of two letters or more: the shape of an abbreviation, and
    the one piece of evidence `fold_word` destroys."""
    return len(w) >= 2 and w.isalpha() and w.isupper()


def _is_word(w: str) -> bool:
    """Lexical, allowing inflection: the system word list is lemma-only.
    Of single letters only a, I and O count, or a lone 'f' outvotes 'ff'."""
    if w in APPARATUS:
        return True
    if len(w) == 1:
        return w in {"a", "i", "o"}
    if w in _DICT:
        return True
    for strip, add in (("s", ""), ("es", ""), ("ed", ""), ("ed", "e"),
                       ("ing", ""), ("ing", "e"), ("ly", ""),
                       ("ies", "y"), ("est", ""), ("er", "")):
        if w.endswith(strip) and len(w) > len(strip) + 2 \
                and (w[:-len(strip)] + add) in _DICT:
            return True
    return False


def build_lexicon(agreed_pages: list, min_count: int = 3) -> Counter:
    """The book's own vocabulary: folded words from text every engine agreed
    on, kept once they recur. A hapax protects nothing."""
    lex = Counter()
    for words in agreed_pages:
        lex.update(fold_word(w) for w in words)
    return Counter({w: n for w, n in lex.items() if n >= min_count})


_ROMAN = re.compile(
    r"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")


def _is_roman(orig: str) -> bool:
    """A numeral as the book prints one: two or more letters, one case
    throughout, valid Roman syntax. Judged on the original, not the fold;
    strict syntax keeps out words like CIVIL and MIDI."""
    t = orig.strip(".,;:")
    if len(t) < 2 or not (t.isupper() or t.islower()):
        return False
    return bool(_ROMAN.match(t.upper()))


# ── what the witness cannot testify to ───────────────────────────────────────
#
# tesseract and Vision have no model of letters like ō, ł, β or Greek, and
# write the nearest Latin letters instead ("chōra" as "chéra"). That is not a
# second reading but the witness being unable to read, so where the readings
# differ only at such letters there is no dispute, and such a word missing
# from the witness's page is not counted against it.
_WITNESS_LETTER = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ]")


def beyond_the_witness(word: str) -> bool:
    """Whether a word holds a letter the witness engines have no model of."""
    return any((ch.isalpha() and not _WITNESS_LETTER.fullmatch(ch))
               or unicodedata.category(ch) == "Mn" for ch in word)


def _letters(word: str) -> str:
    return word.translate(_TYPO).lower().replace("-", "").replace("'", "")


def _differs_only_where_blind(ours: str, theirs: str) -> bool:
    """Whether the witness's reading is ours wherever it could read ours:
    every difference sits on letters of ours that it has no model of."""
    import difflib
    a, b = _letters(ours), _letters(theirs)
    blind = False
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        piece = a[i1:i2]
        if not piece or any(_WITNESS_LETTER.fullmatch(ch) for ch in piece):
            return False        # it read something we do not have, or
        if j2 - j1 > 2 * (i2 - i1):     # differs at a letter it can read
            return False
        blind = True
    return blind


# The long s: an old book sets "Swainſon", the first reader writes s and a
# witness writes f. One such pair may be a real misreading (fat for sat); in
# a book with LONG_S_WANTED of them the witness's f for our s is no dispute.
LONG_S_WANTED = 3


def long_s(ours: str, theirs: str) -> bool:
    """Whether the witness's word is ours with an f where ours has an s,
    and nothing else different."""
    return len(ours) == len(theirs) and ours != theirs and all(
        x == y or (x in "sS" and y == "f") for x, y in zip(ours, theirs))


def _dash_parts(word: str) -> int:
    """How many pieces a dash joins in a token: 2 for well-nigh, 1 for nigh."""
    return len([p for p in word.translate(_TYPO).split("-") if p])


def _view(words: "set | None", fa: str, fb: str) -> "str | None":
    """Which of two readings another reader has on the page: "a", "b", or
    None where it has both, has neither, or was not asked."""
    if words is None or (fa in words) == (fb in words):
        return None
    return "a" if fa in words else "b"


def readers_verdict(a: str, b: str, vision_words: "set | None",
                    second_words: "set | None") -> "dict | None":
    """What the readers beyond the first two make of a dispute the ladder
    left open, or None where neither has a view.

    Each further reader that has exactly one of the two words on the page is
    a vote for it. Vision and the second reader on opposite sides is recorded
    as a split, not guessed: in such splits each has been the one wrong."""
    fa, fb = fold_word(a), fold_word(b)
    v, s = _view(vision_words, fa, fb), _view(second_words, fa, fb)
    if v and s and v != s:
        return {"rung": "abstain", "winner": None, "note": "readers split"}
    side = v or s
    if side is None:
        return None
    return {"rung": "readers" if v and s else "vision" if v else "second",
            "winner": a if side == "a" else b}


# The lexicon and the dictionary rule on what a word is, not on what the
# page says ("appertain" loses to "appear" because the book says "appear"
# often). A verdict of theirs the second reader contradicts is withdrawn, not
# reversed: the rule is usually right, and an open row costs only a look.
OVERRULED = ("lexicon", "dictionary")


def heard_by_the_readers(verdict: dict, a: str, b: str,
                         vision_words, second_words) -> dict:
    """The ladder's verdict on a dispute once the readers beyond the first
    two have been heard. Each is given as a function that reads the page
    when it is first needed and returns that reader's words, or None."""
    rung = verdict.get("rung")
    if rung in OVERRULED:
        fa, fb = fold_word(a), fold_word(b)
        side = _view(second_words(), fa, fb)
        if side and (fa if side == "a" else fb) != fold_word(verdict["winner"]):
            return {"rung": "abstain", "winner": None, "overruled": rung,
                    "note": f"the second reader reads the word the {rung} "
                            "ruled against"}
        return verdict
    if rung == "abstain" and not verdict.get("reviewer"):
        return readers_verdict(a, b, vision_words(), second_words()) or verdict
    return verdict


class SecondWords:
    """The second reader's words on the pages it is asked about, read once
    and cached under the page image's own bytes."""

    def __init__(self, reader, cache=None):
        self.reader, self.cache = reader, cache
        self.asked = 0
        self.unanswered = 0
        self.why_unanswered: "str | None" = None
        self._words: dict = {}

    def words(self, png: str) -> "set | None":
        if png in self._words:
            return self._words[png]
        import hashlib
        from . import second as _second
        try:
            with open(png, "rb") as fh:
                key = "adjudicate:" + hashlib.sha1(fh.read()).hexdigest()
        except OSError:
            return None
        text, known = None, False
        if self.cache is not None:
            try:
                text, known = self.cache.get(key), True
            except KeyError:
                pass
        if not known:
            try:
                from PIL import Image
                with Image.open(png) as im:
                    text = self.reader.read(im)
            except Exception as exc:
                # Could not be asked: not "nothing to say". Not filed, so a
                # later run asks again.
                self.unanswered += 1
                self.why_unanswered = str(exc) or type(exc).__name__
                self._words[png] = None
                return None
            self.asked += 1
            if self.cache is not None:
                self.cache.put(key, text)
        got = None if text is None else \
            {fold_word(w) for w in tokens(_second.plain_words(text))}
        self._words[png] = got
        return got

    def close(self) -> None:
        if self.cache is not None:
            self.cache.save()
        try:
            self.reader.close()
        except Exception:
            pass


def second_words_for(report: "str | None") -> "SecondWords | None":
    """The installed second reader, with its readings kept beside the
    dispute record, or None where there is none to ask."""
    from . import second as _second
    if not _second.available():
        return None
    cache = None
    if report:
        stem = report[:-len(".json")] if report.endswith(".json") else report
        cache = _second.SecondCache(stem + ".second.gz")
    return SecondWords(_second.SecondReader(), cache)


def adjudicate_pair(a: str, b: str, lexicon: Counter,
                    attested_floor: int = 0) -> dict:
    """One dispute between two attested readings, through the ladder.

    attested_floor > 0 gates the dictionary: its winner must also occur at
    least that often in the book's own agreed text, since a misread that
    lands on an English word is a word of the language, not of the book."""
    fa, fb = fold_word(a), fold_word(b)
    if fa == fb:
        return {"rung": "fold", "winner": a}
    if _differs_only_where_blind(a, b):
        return {"rung": "fold", "winner": a, "note": "beyond the witness"}
    if _is_roman(a) or _is_roman(b):
        # a numeral is apparatus that common words and the dictionary always
        # outnumber; only ink evidence or a human settles it
        return {"rung": "abstain", "winner": None, "note": "roman numeral"}
    if _dash_parts(a) != _dash_parts(b):
        # One reader has joined across a dash what the other read as
        # separate words ("a-or" against "or"): not two readings of one word,
        # and no rung can rule on it.
        return {"rung": "abstain", "winner": None, "note": "compound",
                "reviewer": True}
    la, lb = lexicon.get(fa, 0), lexicon.get(fb, 0)
    # The lexicon counts FOLDED tokens, so when the readers disagree on case
    # shape (AI against Al) its counts may be about another word entirely
    # ('al' of et al.). The rungs below stay in charge of that class.
    if _acronym(a) == _acronym(b):
        if la >= 3 and lb == 0:
            return {"rung": "lexicon", "winner": a, "count": la}
        if lb >= 3 and la == 0:
            return {"rung": "lexicon", "winner": b, "count": lb}
    da, db = _is_word(fa), _is_word(fb)
    if da and not db:
        if attested_floor and lexicon.get(fa, 0) < attested_floor:
            return {"rung": "abstain", "winner": None, "note": "ungated word"}
        return {"rung": "dictionary", "winner": a}
    if db and not da:
        if attested_floor and lexicon.get(fb, 0) < attested_floor:
            return {"rung": "abstain", "winner": None, "note": "ungated word"}
        return {"rung": "dictionary", "winner": b}
    return {"rung": "abstain", "winner": None}


def _stitch_page_turns(pages: dict, shipped_last: dict) -> int:
    """Join the witness's page-turn hyphen fragments the way the built book
    joined its own, and only then.

    A fragment joins one of the next page's first tokens only when the result
    folds to the shipped page's last word. Empty witness pages are skipped.

    pages: page index -> [tokens, boxes, cboxes], mutated in place."""
    order = [i for i in sorted(pages) if pages[i][0]]
    stitched = 0
    for a, b in zip(order, order[1:]):
        ta, tb = pages[a][0], pages[b][0]
        frag = ta[-1]
        if not (len(frag) >= 2 and frag.endswith("-")
                and frag[-2].isalnum()):
            continue
        # the next page may open with its running head, so the completing
        # token is sought among the first few
        for k, cand in enumerate(tb[:8]):
            joined = frag[:-1] + cand
            if fold_word(joined) == shipped_last.get(a):
                ta[-1] = joined
                del tb[k]
                del pages[b][1][k]
                del pages[b][2][k]
                stitched += 1
                break
    return stitched


# A replace block this long is a REGION the two readers disagree about (they
# walked the blocks in different orders), not a list of word disputes.
SEAM_RUN = 3
# Inside such a region a pair is kept only if it could be one ink read twice:
# readings that rhyme and run to roughly the same length.
SEAM_KEEP_RATIO = 0.5
SEAM_KEEP_LEN = 2
# In shorter blocks, a pair that could not be one word read twice is a seam
# when surya read that very word elsewhere on the page: displaced, not
# misread.


# Words surya read where tesseract has no trace: tesseract cannot invent, so
# a run of them is either small print it fumbled or invention. Ink under the
# claimed words separates the two (photo texture defeats the test, so the
# tier is warn-only).
SURYA_RUN_MIN = 3          # runs shorter than this fold into the stat
SURYA_INKLESS = 0.005      # letterform ink below this = words over blank


def surya_only_runs(s_tok: list, t_tok: list,
                    skip_folds: "set | None" = None) -> tuple:
    """(fraction, count, runs) of surya words tesseract has no trace of.

    A word counts when its fold is at least three characters and appears
    nowhere in tesseract's reading; `skip_folds` excludes words already
    captured as disputes. Runs are contiguous counted words in reading order.
    """
    t_set = {fold_word(w) for w in t_tok}
    skip = skip_folds or set()
    eligible = only = 0
    runs = []
    cur, cur_only, shorts = [], 0, []

    def close():
        nonlocal cur, cur_only, shorts
        if cur_only >= SURYA_RUN_MIN:
            runs.append((list(cur), cur_only))
        cur, cur_only, shorts = [], 0, []

    for w in s_tok:
        f = fold_word(w)
        # A word the witness could not have read says nothing by its absence.
        if len(f) < 3 or beyond_the_witness(w):
            # Short words neither witness nor convict, but the run's text must
            # be the page's verbatim span, so interior shorts ride along;
            # leading and trailing ones are trimmed.
            if cur:
                shorts.append(w)
            continue
        eligible += 1
        if f not in t_set and f not in skip:
            only += 1
            if cur:
                cur.extend(shorts)
            shorts = []
            cur.append(w)
            cur_only += 1
        else:
            close()
    close()
    return (only / max(1, eligible), only, runs)


def _run_starts(s_tok: list, runs: list) -> list:
    """Where each of surya_only_runs' runs begins among the page's tokens,
    each looked for after the one before; None for a run not found."""
    starts, at = [], 0
    for words, _n in runs:
        n = len(words)
        found = next((k for k in range(at, len(s_tok) - n + 1)
                      if s_tok[k:k + n] == words), None)
        starts.append(found)
        if found is not None:
            at = found + n
    return starts


def _fold_stream_char(ch: str) -> str:
    """One layer character folded for matching: case and curly quotes
    dropped, whitespace removed, since the layer breaks lines and sometimes
    joins words where the book text has spaces."""
    ch = ch.translate(_TYPO).casefold()
    return "" if ch.isspace() else ch


def _run_box(page, run: list) -> "list | None":
    """Top-down fraction box for a run, located in the PDF's own text layer
    (surya's geometry). Matched character by character on folded text; a
    miss degrades to no crop, never a wrong one.
    """
    try:
        tp = page.get_textpage()
        n = tp.count_chars()
        if not n:
            return None
        raw = tp.get_text_range(0, n)
        stream, idx = [], []
        for k, ch in enumerate(raw):
            f = _fold_stream_char(ch)
            for fc in f:
                stream.append(fc)
                idx.append(k)
        needle = "".join(_fold_stream_char(c) for c in " ".join(run))
        if len(needle) < 8:
            return None
        pos = "".join(stream).find(needle)
        if pos < 0:
            return None
        ks = idx[pos:pos + len(needle)]
        l = b = r = t = None
        for k in range(ks[0], ks[-1] + 1):
            try:
                x0, y0, x1, y1 = tp.get_charbox(k)
            except Exception:
                continue
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                continue
            l = x0 if l is None else min(l, x0)
            b = y0 if b is None else min(b, y0)
            r = x1 if r is None else max(r, x1)
            t = y1 if t is None else max(t, y1)
        if l is None:
            return None
        from .pdf_frame import _page_frame, _pdf_box_to_normalized
        return list(_pdf_box_to_normalized((l, b, r, t), _page_frame(page)))
    except Exception:
        return None


def _crop_read_tsv(png: str, box: list) -> "tuple | None":
    """(tokens, page-fraction boxes) read from the crop at this box, or None
    when the crop cannot be attempted.

    The layer has block boxes only, so the box is a claim; reading the crop
    as a single block (so layout analysis cannot discard it) makes it a
    second tesseract testimony.
    """
    try:
        import cv2
        g = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        h, w = g.shape[:2]
        x0, y0 = max(0, int(box[0] * w) - 40), max(0, int(box[1] * h) - 8)
        x1, y1 = min(w, int(box[2] * w) + 40), min(h, int(box[3] * h) + 8)
        crop = g[y0:y1, x0:x1]
        if crop.size < 400:
            return None
        cp = png + ".crop.png"
        cv2.imwrite(cp, crop)
        r = subprocess.run(["tesseract", cp, "stdout", "--psm", "6", "tsv"],
                           capture_output=True, text=True, timeout=60)
        toks, boxes = [], []
        for line in r.stdout.splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 12 and f[0] == "5" and f[11].strip():
                try:
                    left, top = float(f[6]), float(f[7])
                    bw, bh = float(f[8]), float(f[9])
                except ValueError:
                    continue
                toks.append(f[11].strip())
                boxes.append([(x0 + left) / w, (y0 + top) / h,
                              (x0 + left + bw) / w, (y0 + top + bh) / h])
        return toks, boxes
    except Exception:
        return None


# The verdict bands, from the crop's own reading. RUN_CONFIRM: the same text.
# RUN_LOCATED: the second look found the place, the differences being crop-
# edge fragments and degraded print. Below that the crop shows unrelated ink.
# An empty read is silence for ink to arbitrate.
RUN_CONFIRM = 0.8
RUN_LOCATED = 0.3


def _run_verdict(run_words: list, crop_tokens: "list | None") -> str:
    if crop_tokens is None:
        return "advisory"
    want = {fold_word(w) for w in run_words if len(fold_word(w)) >= 3}
    got = {fold_word(w) for w in crop_tokens if len(fold_word(w)) >= 3}
    if not got:
        return "silent"
    if not want:
        return "advisory"
    ov = len(want & got) / len(want)
    if ov >= RUN_CONFIRM:
        return "confirmed"
    if ov >= RUN_LOCATED:
        return "located"
    return "advisory"


def _word_anchor(page, run_words: list) -> "list | None":
    """An approximate box from the run's longest distinctive word, for runs
    scattered across blocks: enough to show the neighbourhood, never enough
    to trust for ink."""
    for w in sorted(set(run_words), key=len, reverse=True):
        if len(fold_word(w)) < 6:
            break
        box = _run_box(page, [w])
        if box:
            return box
    return None


def _ink_under(png: str, box: list) -> "float | None":
    """Letterform ink fraction inside a fraction box of the rendered page."""
    try:
        import cv2
        import numpy as np
        g = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        if g is None:
            return None
        h, w = g.shape[:2]
        x0, y0 = max(0, int(box[0] * w) - 4), max(0, int(box[1] * h) - 4)
        x1, y1 = min(w, int(box[2] * w) + 4), min(h, int(box[3] * h) + 4)
        crop = g[y0:y1, x0:x1]
        if crop.size < 100:
            return None
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        hat = cv2.morphologyEx(crop, cv2.MORPH_BLACKHAT, k)
        return float((hat > 40).mean())
    except Exception:
        return None


def _page_text_density(t_tok: list, t_box: list) -> "float | None":
    """Characters per fraction-area of the page's own witnessed words: the
    baseline a claimed run's density is compared against. Tiny print runs
    2-3x above it, so the ratio annotates suspicion rather than convicting."""
    chars = area = 0.0
    for w, b in zip(t_tok, t_box):
        if not b:
            continue
        a = max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1]))
        if a <= 0:
            continue
        chars += len(fold_word(w))
        area += a
    return (chars / area) if area > 1e-6 else None


def align_disputes(ours: list, theirs: list, stats: "Counter | None" = None
                   ) -> list:
    """Word-level disagreements between two readings of one page, by
    sequence alignment on folded forms: replacements only, since insertions
    and deletions are layout noise.

    Each dispute is (our word, their word, their index, our index): the
    witness index finds the ink, ours is the word's address in the book."""
    import difflib
    fo = [fold_word(w) for w in ours]
    ft = [fold_word(w) for w in theirs]
    ours_bag = Counter(fo)
    sm = difflib.SequenceMatcher(None, fo, ft, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace" or (i2 - i1) != (j2 - j1):
            continue
        run = i2 - i1
        for k in range(run):
            a, b = ours[i1 + k], theirs[j1 + k]
            fa, fb = fo[i1 + k], ft[j1 + k]
            could_be_one_word = (
                abs(len(fa) - len(fb)) <= SEAM_KEEP_LEN
                and difflib.SequenceMatcher(None, fa, fb).ratio()
                >= SEAM_KEEP_RATIO)
            if not could_be_one_word and (run >= SEAM_RUN
                                          or ours_bag[fb]):
                if stats is not None:
                    stats["seam"] += 1
                continue
            out.append((a, b, j1 + k, i1 + k))
    return out


# ── the verb ─────────────────────────────────────────────────────────────────

def epub_page_texts(epub_path: str) -> dict:
    # a page is a page whether the book is a file per page or bound into
    # chapters; every address in a dispute record is a word of a page
    from . import binding
    out = {}
    for i, b in binding.page_bodies(epub_path).items():
        # entities unescape after the tag strip, as compare does: &amp;c.
        # must reach the readers as &c., never as a token 'amp'
        out[i] = html.unescape(re.sub(r"<[^>]+>", " ", b))
    return out


ALIGN_DRIFT = 12        # how far ahead in the PDF a book page may sit
ALIGN_FLOOR = 0.25      # token overlap below this is not the same page
ALIGN_SHOP = 30         # pages shorter than this never shop the window


def _page_similarity(epub_folds: set, tess_folds: set) -> float:
    """How much of the BOOK page the witness page explains.

    Directional on purpose: a symmetric score rates any short page 1.0
    against a superset (a title page against the contents that quotes it),
    and the forward-only walker then skips past real pages.
    """
    if not epub_folds or not tess_folds:
        return 0.0
    return len(epub_folds & tess_folds) / len(epub_folds)


def _explains_witness(epub_folds: set, tess_folds: set) -> float:
    if not tess_folds:
        return 0.0
    return len(epub_folds & tess_folds) / len(tess_folds)


def main(epub: str, pdf: str, report: "str | None" = None,
         scale: float = 200 / 72, limit: "int | None" = None,
         second: "SecondWords | None" = None) -> int:
    from concurrent.futures import ThreadPoolExecutor
    if not _tesseract_present():
        print("[!] tesseract is not installed, and it is the witness every "
              "page is checked against: nothing was checked and no dispute "
              "record is written (macOS: brew install tesseract; Debian: "
              "apt install tesseract-ocr)")
        return 2
    tmp = tempfile.mkdtemp(prefix="adjudicate_")
    pool = ThreadPoolExecutor(
        max_workers=max(1, min(TESS_WORKERS, os.cpu_count() or 1)))
    try:
        return _adjudicate(epub, pdf, report, scale, limit, tmp, pool, second)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(tmp, ignore_errors=True)
        if second is not None:
            second.close()


def _adjudicate(epub: str, pdf: str, report: "str | None", scale: float,
                limit: "int | None", tmp: str, pool,
                second: "SecondWords | None" = None) -> int:
    import pypdfium2 as pdfium
    pages = epub_page_texts(epub)
    doc = pdfium.PdfDocument(pdf)
    have_vision = read_vision.__doc__ is not None and _vision_present()

    surya_tokens = {i: tokens(t) for i, t in pages.items()}
    align_stats = Counter()
    agreed, per_page = [], {}
    surya_only = []
    disputes = []
    n_done = 0
    witness = {}
    pdf_of = {}

    # The book's pages and the PDF's need not align one to one (dropped
    # blanks and duplicates), so page i of the book sits at page j >= i of
    # the PDF. The walk is monotone with a bounded lookahead; a book page
    # nothing in the window resembles goes unwitnessed and is counted.
    tess_cache: dict = {}       # PDF page -> the reading, as it comes in
    unread: set = set()         # PDF pages tesseract could not read
    ahead = 2 * getattr(pool, "_max_workers", 1)

    def read_page(png, width, height):
        tsv = read_tesseract_tsv(png)
        if tsv is None:
            return None
        return list(_tsv_tokens(tsv, width, height)) + [png]

    def ask(j):
        # Rendered here, on the one thread pdfium is safe on; read there.
        if j not in tess_cache:
            png = f"{tmp}/p{j}.png"
            img = doc[j].render(scale=scale, draw_annots=False).to_pil()
            img.save(png, compress_level=1)
            tess_cache[j] = pool.submit(read_page, png, img.width, img.height)

    def tess_page(j):
        # The next pages are started while this one is waited for. A --limit
        # run stops asking where it will stop looking.
        reach = ahead if not limit else max(1, min(ahead, limit - n_done + 1))
        for k in range(j, min(len(doc), j + reach)):
            ask(k)
        data = tess_cache[j].result()
        if data is None:
            unread.add(j)
        return data

    drifted = unmatched = 0
    # Only a book whose page count disagrees with its PDF needs the walk:
    # aligned books pair by position, and the matcher can desynchronise on
    # a sparse page and shred a clean book.
    drift_mode = len(pages) != len(doc)
    j = 0
    for i in sorted(pages):
        if limit and n_done >= limit:
            break
        if j >= len(doc):
            break
        n_done += 1
        if not drift_mode:
            data = tess_page(i) if i < len(doc) else None
            if data is None:
                continue
            witness[i] = data
            pdf_of[i] = i
            continue
        epub_folds = {fold_word(w) for w in surya_tokens[i]
                      if len(fold_word(w)) >= 3}
        if len(epub_folds) < 8:
            # A plate or near-blank page has nothing to match on: take the
            # next PDF page.
            data = tess_page(j)
            if data is not None:
                witness[i] = data
                pdf_of[i] = j
            j += 1
            continue
        def sim_at(cand):
            data = tess_page(cand)
            if data is None:
                return 0.0
            return _page_similarity(
                epub_folds, {fold_word(w) for w in data[0]
                             if len(fold_word(w)) >= 3})
        here = sim_at(j)
        best, best_sim = j, here
        if here < 0.5 and len(epub_folds) >= ALIGN_SHOP:
            # Shop the window only when the expected page is doubtful and the
            # page has words enough to identify itself. A jump needs evidence
            # both ways, or a contents page swallows every title near it.
            for cand in range(j + 1, min(len(doc), j + 1 + ALIGN_DRIFT)):
                sim = sim_at(cand)
                if sim >= max(0.5, best_sim + 0.2):
                    data = tess_page(cand)
                    back = _explains_witness(
                        epub_folds, {fold_word(w) for w in data[0]
                                     if len(fold_word(w)) >= 3})                         if data else 0.0
                    if back >= 0.2:
                        best, best_sim = cand, sim
                if sim > 0.8:
                    break
        if best_sim < ALIGN_FLOOR:
            unmatched += 1
            j += 1                          # the prior still walks forward
            continue
        drifted += best != j
        witness[i] = tess_page(best)
        pdf_of[i] = best
        j = best + 1
    if unread:
        shown = ", ".join(str(j) for j in sorted(unread)[:12]) \
            + (", …" if len(unread) > 12 else "")
        print(f"[!] tesseract could not read {len(unread)} page(s) of the "
              f"PDF ({shown}); the book's pages there were NOT checked")
    if n_done and not witness:
        print("[!] no page of this book met a witness reading, so nothing "
              "was checked; no dispute record is written")
        return 2
    shipped_last = {i: fold_word(surya_tokens[i][-1])
                    for i in witness if surya_tokens.get(i)}
    n_stitched = _stitch_page_turns(
        {i: w[:3] for i, w in witness.items()}, shipped_last)
    for i in sorted(witness):
        t_tok, t_box, t_cbox, png = witness[i]
        s_tok = surya_tokens[i]
        pairs = align_disputes(s_tok, t_tok, align_stats)
        pair_set = {fold_word(p[0]) for p in pairs} | \
                   {fold_word(p[1]) for p in pairs}
        agreed.append([fold_word(w) for w in s_tok
                       if fold_word(w) not in pair_set])
        frac, only, runs = surya_only_runs(
            s_tok, t_tok, skip_folds={fold_word(p[0]) for p in pairs})
        page_rows = []
        if runs:
            base = _page_text_density(t_tok, t_box)
            crop_pairs = []
            for (run_words, n_only), run_at in zip(runs,
                                                   _run_starts(s_tok, runs)):
                box = _run_box(doc[pdf_of[i]], run_words)
                crop = _crop_read_tsv(png, box) if box else None
                verdict = _run_verdict(run_words,
                                       crop[0] if crop else None)
                why = None if box else "unlocated"
                approx = False
                ink = density = None
                if verdict == "silent":
                    # Nothing readable where the layer puts these words:
                    # blank paper is the phantom signature.
                    ink = _ink_under(png, box)
                    if ink is not None and ink >= SURYA_INKLESS:
                        # inked but unreadable (rotated or display type):
                        # the box stays for the reader, the ink figure goes
                        verdict, ink = "advisory", None
                        why = "inked-unreadable"
                elif verdict == "located":
                    # Only clean, word-shaped, equal-length differences go
                    # to the ladder; edge fragments and noise stay.
                    import difflib as _dl
                    ct, cb = crop
                    fo = [fold_word(w) for w in run_words]
                    ft = [fold_word(w) for w in ct]
                    sm = _dl.SequenceMatcher(None, fo, ft, autojunk=False)
                    for tag, i1, i2, j1, j2 in sm.get_opcodes():
                        if tag != "replace" or (i2 - i1) != (j2 - j1):
                            continue
                        for k in range(i2 - i1):
                            a, b = run_words[i1 + k], ct[j1 + k]
                            if _is_word(fold_word(b)) and                                     abs(len(a) - len(b)) <= 3:
                                crop_pairs.append(
                                    (a, b, cb[j1 + k]
                                     if j1 + k < len(cb) else None,
                                     None if run_at is None
                                     else run_at + i1 + k))
                elif verdict == "advisory":
                    if box is not None:
                        why = "unrelated"
                        box = None
                if box is None and why in ("unlocated", "unrelated"):
                    box = _word_anchor(doc[pdf_of[i]], run_words)
                    approx = box is not None
                if box and base and verdict == "silent":
                    a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                    if a > 1e-6:
                        density = (sum(len(fold_word(w))
                                       for w in run_words) / a) / base
                page_rows.append({
                    "page": i, "pdf_page": pdf_of[i], "n": n_only,
                    # whole: a "delete run" decision is matched against it
                    "text": " ".join(run_words), "verdict": verdict,
                    "why": why, "approx": approx, "box": box, "ink": ink,
                    "density": density})
        if page_rows:
            surya_only.append({"page": i, "pdf_page": pdf_of[i],
                               "fraction": round(frac, 4),
                               "words": only, "runs": page_rows})
        per_page[i] = {"pairs": pairs, "png": png, "boxes": t_box,
                       "cboxes": t_cbox}
        # Set after the page's entry is made, or it would be replaced.
        if page_rows and crop_pairs:
            per_page[i]["crop_pairs"] = crop_pairs

    lexicon = build_lexicon(agreed)
    rungs = Counter()
    n_overruled = 0
    n_long_s = 0
    prints_long_s = sum(long_s(a, b) for info in per_page.values()
                        for a, b, _, _ in info["pairs"]) >= LONG_S_WANTED
    for i, info in per_page.items():
        heard: dict = {}        # each further reader reads a page once

        def vision_words(info=info, heard=heard):
            if not have_vision:
                return None
            if "vision" not in heard:
                v = read_vision(info["png"])
                heard["vision"] = {fold_word(w) for w in tokens(v or "")}
            return heard["vision"]

        def second_words(info=info):
            return second.words(info["png"]) if second is not None else None

        for a, b, cbox, at in info.get("crop_pairs", []):
            verdict = adjudicate_pair(a, b, lexicon)
            if verdict["rung"] == "fold":
                continue
            rungs[verdict["rung"]] += 1
            row = {"page": i, "pdf_page": pdf_of.get(i, i),
                   "surya": a, "tesseract": b,
                   "rung": verdict["rung"],
                   "winner": verdict.get("winner"),
                   "shipped": a, "box": cbox,
                   "via": "crop"}
            if at is not None:      # addressed like any other disputed word
                row.update(site_address(surya_tokens[i], at))
            disputes.append(row)
        for a, b, j, at in info["pairs"]:
            if prints_long_s and long_s(a, b):
                n_long_s += 1
                continue                    # the witness cannot read the letter
            verdict = adjudicate_pair(a, b, lexicon)
            if verdict["rung"] == "fold":
                continue                    # policy, not a dispute
            verdict = heard_by_the_readers(verdict, a, b, vision_words,
                                           second_words)
            n_overruled += "overruled" in verdict
            rungs[verdict["rung"]] += 1
            boxes, cboxes = info["boxes"], info["cboxes"]
            row = {"page": i, "pdf_page": pdf_of.get(i, i),
                   "surya": a, "tesseract": b,
                   "rung": verdict["rung"],
                   "winner": verdict.get("winner"),
                   "shipped": a,
                   "box": boxes[j] if j < len(boxes) else None}
            if verdict.get("note"):
                row["note"] = verdict["note"]
            if verdict.get("overruled"):
                row["overruled"] = verdict["overruled"]
            if j < len(cboxes) and cboxes[j] != row["box"]:
                row["cbox"] = cboxes[j]
            row.update(site_address(surya_tokens[i], at))
            disputes.append(row)

    print(f"pages examined: {n_done}")
    if drifted or unmatched:
        print(f"alignment: {drifted} page(s) sat later in the PDF than in "
              f"the book"
              + (f"; {unmatched} matched nothing in the window and went "
                 f"unwitnessed" if unmatched else ""))
    if n_long_s:
        print(f"long s: {n_long_s} word(s) the witness read with an f where "
              f"the book prints a long s, and we an s — not disputes")
    if align_stats["seam"]:
        print(f"reading order: {align_stats['seam']} word pair(s) discarded "
              f"where the readers walked the page in different orders — the "
              f"words were never looking at the same ink")
    if n_stitched:
        print(f"page-turn hyphens: {n_stitched} witness fragment(s) "
              f"stitched to match the built book's own joins")
    print(f"book lexicon: {len(lexicon)} recurring agreed words")
    if second is not None:
        print(f"second reader: {len(second._words)} page(s) with a dispute "
              f"were put to it"
              + (f" ({second.asked} read now, the rest remembered)"
                 if second.asked != len(second._words) else "")
              + (f"; {n_overruled} verdict(s) of the lexicon or the "
                 f"dictionary withdrawn because it reads the other word"
                 if n_overruled else ""))
        if second.unanswered:
            print(f"[!] the second reader could not be asked about "
                  f"{second.unanswered} of those pages "
                  f"({second.why_unanswered}); their disputes were settled "
                  f"without it, and another run will ask again")
    print(f"disputes: {len(disputes)}"
          + (f"  ({', '.join(f'{k}:{v}' for k, v in rungs.most_common())})"
             if disputes else ""))
    for dd in disputes[:40]:
        w = dd["winner"]
        note = ("agrees with shipped" if w == dd["surya"] else
                "AGAINST shipped" if w else "unresolved")
        print(f"   p{dd['page']:>4} surya={dd['surya']!r:<20} "
              f"tess={dd['tesseract']!r:<20} {dd['rung']:<10} {note}")
    if len(disputes) > 40:
        print(f"   … and {len(disputes) - 40} more")
    n_runs = sum(len(p["runs"]) for p in surya_only)
    if n_runs:
        vc = Counter(r.get("verdict") for p in surya_only for r in p["runs"])
        inkless = sum(1 for p in surya_only for r in p["runs"]
                      if r["ink"] is not None and r["ink"] < SURYA_INKLESS)
        n_cp = sum(len(v.get("crop_pairs", [])) for v in per_page.values())
        seen = vc.get("confirmed", 0) + vc.get("located", 0)
        print(f"surya-only: {n_runs} run(s) of words the page read missed — "
              f"{seen} seen by a second look"
              + (f" ({n_cp} word difference(s) to the ladder)" if n_cp else "")
              + f", {vc.get('advisory', 0) + vc.get('silent', 0)} advisory"
              + (f" — {inkless} OVER BLANK PAPER" if inkless else ""))
    if report:
        record = {"epub": epub, "pdf": pdf, "pages": n_done,
                  "page_files": len(pages), "tokens": TOKENS,
                  "lexicon_size": len(lexicon),
                  "rungs": dict(rungs), "disputes": disputes,
                  "surya_only": surya_only}
        if unread:      # the pages this record cannot speak for
            record["unread_pdf_pages"] = sorted(unread)
        with open(report, "w") as fh:
            json.dump(record, fh, indent=1)
        print(f"report written: {report}")
    return 0


def _vision_present() -> bool:
    try:
        import Vision  # noqa: F401
        return True
    except ImportError:
        return False


def calibrate(pdf: str, epub: "str | None" = None,
              limit: "int | None" = None, scale: float = 200 / 72,
              degrade: bool = False,
              second: "SecondWords | None" = None) -> dict:
    """Score the engines, and each rung of the ladder, against a born-digital
    book's own text: real disputes put through the ladder where the truth is
    known, each rung's verdicts counted right, wrong, or settleable abstains.

    --degrade re-renders each page through synthetic damage (blur, downscale)
    first, since the real workload is degraded type.
    """
    tmp = tempfile.mkdtemp(prefix="calibrate_")
    try:
        return _calibrate(pdf, epub, limit, scale, degrade, tmp, second)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if second is not None:
            second.close()


def _calibrate(pdf: str, epub: "str | None", limit: "int | None",
               scale: float, degrade: bool, tmp: str,
               second: "SecondWords | None" = None) -> dict:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf)
    engines = {"tesseract": Counter(), "vision": Counter()}
    cal_stats = Counter()
    shipped = epub_page_texts(epub) if epub else {}
    agreed, dispute_rows = [], []
    n = 0
    for i in range(len(doc)):
        if limit and n >= limit:
            break
        truth_txt = doc[i].get_textpage().get_text_bounded()
        truth = tokens(truth_txt)
        if len(truth) < 100:
            continue
        n += 1
        png = f"{tmp}/p{i}.png"
        img = doc[i].render(scale=scale,
                            draw_annots=False).to_pil()
        if degrade:
            from PIL import ImageFilter
            img = img.convert("L").filter(ImageFilter.GaussianBlur(1.1))
            img = img.resize((img.width * 2 // 3, img.height * 2 // 3))
            img = img.resize((img.width * 3 // 2, img.height * 3 // 2))
        img.save(png)
        truth_f = Counter(fold_word(w) for w in truth)
        reads = {}
        vis_sets = {}
        sec_sets = second.words(png) if second is not None else None
        if sec_sets is not None:
            # scored as a vocabulary, which is all a rung asks of it
            c = engines.setdefault("second", Counter())
            c["truth"] += len(truth_f)
            c["got"] += len(sec_sets)
            c["hit"] += len(set(truth_f) & sec_sets)
        for name, reader in (("tesseract", read_tesseract),
                             ("vision", read_vision)):
            got = reader(png)
            if got is None:
                continue
            reads[name] = got
            got_f = Counter(fold_word(w) for w in tokens(got))
            if name == "vision":
                vis_sets = set(got_f)
            inter = sum((truth_f & got_f).values())
            engines[name]["truth"] += sum(truth_f.values())
            engines[name]["got"] += sum(got_f.values())
            engines[name]["hit"] += inter
        # the ladder, on real disputes with the answer key in hand
        ours = tokens(shipped.get(i, "")) if shipped else truth
        wit = tokens(reads.get("tesseract", ""))
        if not wit:
            continue
        pairs = align_disputes(ours, wit, cal_stats)
        pair_set = {fold_word(p[0]) for p in pairs} | \
                   {fold_word(p[1]) for p in pairs}
        agreed.append([w for w in ours if fold_word(w) not in pair_set])
        for a, b, _, _ in pairs:
            fa, fb = fold_word(a), fold_word(b)
            dispute_rows.append({
                "page": i, "a": a, "b": b,
                "ta": truth_f.get(fa, 0) > 0, "tb": truth_f.get(fb, 0) > 0,
                "va": fa in vis_sets, "vb": fb in vis_sets,
                "vision": "vision" in reads,
                "sa": sec_sets is not None and fa in sec_sets,
                "sb": sec_sets is not None and fb in sec_sets,
                "second": sec_sets is not None})

    lexicon = build_lexicon(agreed)

    def score(rows, floor):
        table = {}
        for r in rows:
            v = adjudicate_pair(r["a"], r["b"], lexicon,
                                attested_floor=floor)
            # the same hearing the adjudicator gives, on the same words
            v = heard_by_the_readers(
                v, r["a"], r["b"],
                lambda: {fold_word(w) for w, has in ((r["a"], r["va"]),
                                                     (r["b"], r["vb"])) if has}
                if r.get("vision", True) else None,
                lambda: {fold_word(w) for w, has in ((r["a"], r.get("sa")),
                                                     (r["b"], r.get("sb"))) if has}
                if r.get("second") else None)
            rung = v["rung"]
            winner = v["winner"]
            if v.get("overruled"):
                rung = f"{v['overruled']}, withdrawn"
            elif v.get("note") == "readers split":
                rung = "readers split"
            rs = table.setdefault(rung, Counter())
            if winner is None:
                rs["settleable" if (r["ta"] != r["tb"]) else "truly_open"] += 1
            else:
                right = r["ta"] if fold_word(winner) == fold_word(r["a"])                     else r["tb"]
                wrong = r["tb"] if fold_word(winner) == fold_word(r["a"])                     else r["ta"]
                if right and not wrong:
                    rs["right"] += 1
                elif wrong and not right:
                    rs["WRONG"] += 1
                else:
                    rs["unjudgeable"] += 1
        return table

    variants = {"ungated": score(dispute_rows, 0),
                "gated(1)": score(dispute_rows, 1),
                "gated(2)": score(dispute_rows, 2)}
    rung_score = variants["ungated"]

    print(f"pages scored: {n}" + ("  (degraded renders)" if degrade else ""))
    for name, c in engines.items():
        if not c.get("got"):
            print(f"  {name:<10} (unavailable)")
            continue
        print(f"  {name:<10} recall {c['hit']/max(1,c['truth']):.4f}  "
              f"precision {c['hit']/max(1,c['got']):.4f}")
    if cal_stats["seam"]:
        # seam pairs are rightly excluded, but the exclusion must show
        print(f"  seam-discarded: {cal_stats['seam']} pair(s) excluded "
              f"from scoring (readers walked the page in different orders)")
    if dispute_rows:
        print(f"  ladder, on {len(dispute_rows)} real disputes with truth known:")
        for name, table in variants.items():
            print(f"   [{name}]")
            for rung, rs in sorted(table.items()):
                print(f"    {rung:<12} " + "  ".join(f"{k}={v}" for k, v in
                                                     sorted(rs.items())))
        import os as _os
        rows_path = _os.environ.get("CODICOLOGY_ROWS")
        if rows_path:
            with open(rows_path, "a") as fh:
                for r in dispute_rows:
                    fh.write(json.dumps(r) + "\n")
            print(f"  rows appended: {rows_path}")
    return {"pages": n, "engines": {k: dict(v) for k, v in engines.items()},
            "rungs": {k: dict(v) for k, v in rung_score.items()}}
