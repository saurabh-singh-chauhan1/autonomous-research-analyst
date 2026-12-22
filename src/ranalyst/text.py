"""Text utilities every check relies on: tokens, sentences, numbers and locating a quote in a passage.

All of it is deterministic, so the checks that decide what reaches the report never depend on a model.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")
STOP = set("""a an and are as at be been being but by can could did do does for from had has have he her his how i if in
into is it its may might more most much no nor not of on or our out over she so some such than that the their them
then there these they this those through to too under up very was we were what when where which while who whom why
will with would you your also about after again against all am any because before below between both during each
few further here just only other own same should until s t don now said says per via within without new one two""".split())

_SUFFIXES = ("ization", "ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    """A tiny, predictable stemmer: enough to match 'batteries'/'battery', 'manufacturing'/'manufacturer'."""
    if len(word) <= 4 or word[0].isdigit():
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            base = word[: -len(suf)]
            return base + "y" if suf in ("ies", "ied") else base
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t.strip("-")) for t in _TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


def content_words(text: str) -> set[str]:
    """Content words (stemmed, no numbers); hyphenated words also count as their parts ('grid-scale' -> grid, scale)."""
    out = set()
    for t in tokenize(text):
        if t[0].isdigit():
            continue
        out.add(t)
        if "-" in t:
            out.update(stem(x) for x in t.split("-") if len(x) > 2 and x not in STOP and not x[0].isdigit())
    return out


def jaccard(a: str, b: str) -> float:
    x, y = content_words(a), content_words(b)
    return len(x & y) / len(x | y) if x and y else 0.0


# --------------------------------------------------------------------------- sentences
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|approx|incl|no|fig|dr|mr|mrs|ms|inc|ltd|pvt|pte|llc|plc|co|corp|u\.s|st|"
                     r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|rs|bn|mn)\.$", re.I)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) spans of sentences in `text`; keeps offsets so a sentence can be cited exactly."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in re.finditer(r"[.!?](?=[\"')\]]*\s+[A-Z0-9\"'(\[])|\n\s*\n|\n(?=\s*[-*•#|])", text):
        end = m.end()
        piece = text[start:end]
        if m.group().startswith(".") and _ABBREV.search(piece.rstrip()):
            continue
        if re.search(r"\d\.$", piece.rstrip()) and end < len(text) and text[end:end + 2].strip()[:1].isdigit():
            continue
        spans.append((start, end))
        start = end
    spans.append((start, len(text)))
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e - s > 1:
            out.append((s, e))
    return out


def sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in split_sentences(text)]


# --------------------------------------------------------------------------- numbers
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9,
          "trillion": 1e12, "tn": 1e12, "crore": 1e7, "cr": 1e7, "lakh": 1e5, "lakhs": 1e5}
_NUM = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<scale>thousand|million|billion|trillion|crore|lakhs?|mn|bn|tn|cr|k|m|b)\b)?"
    r"(?P<pct>\s?(?:%|percent|per cent))?", re.I)
_YEARISH = re.compile(r"^(19|20)\d{2}$")


def numbers(text: str, keep_years: bool = True) -> list[float]:
    """Every number in the text, scaled ('1.2 billion' -> 1.2e9, '₹4,500 crore' -> 4.5e10, '12%' -> 12).

    Small integers used as ordinals or list markers are kept too: a claim saying '3 plants' needs the 3 in its
    quote just as much as '3.2 GWh' does.
    """
    out: list[float] = []
    for m in _NUM.finditer(text):
        raw = m.group("num").replace(",", "")
        if not keep_years and _YEARISH.match(raw) and not m.group("scale") and not m.group("pct"):
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        scale = (m.group("scale") or "").lower()
        if scale:
            # a bare 'm'/'b' after a number is ambiguous ('5 m' could be metres): only scale when it is attached
            if scale in ("m", "b", "k") and m.group(0)[len(m.group("num")):].startswith(" "):
                pass
            else:
                v *= _SCALE.get(scale, 1)
        out.append(v)
    return out


def number_matches(value: float, pool: list[float], rel: float = 0.012) -> bool:
    """True when `value` appears in `pool`, allowing rounding (4.88 vs 4.9) and %/fraction (12% vs 0.12)."""
    for p in pool:
        for cand in (p, p * 100, p / 100):
            if cand == value:
                return True
            if float(value).is_integer() and float(cand).is_integer() and abs(value) < 1e5:
                continue  # whole numbers (years, counts, '6,000 cycles') must match exactly
            if value and abs(cand - value) / abs(value) <= rel:
                return True
            # rounding to the precision written in the claim: "about 4.9" vs "4.88", "38%" vs "37.6%"
            if value and value == round(cand, max(0, _decimals(value))) and abs(cand - value) / abs(value) < 0.05:
                return True
    return False


def _decimals(v: float) -> int:
    s = repr(v)
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


def unsupported_numbers(claim: str, evidence: str) -> list[float]:
    pool = numbers(evidence)
    return [v for v in numbers(claim) if not number_matches(v, pool)]


# --------------------------------------------------------------------------- quote location
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                         "\u2212": "-", "\u00a0": " ", "\u2009": " ", "\u202f": " "})


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    """Lowercased text with unified quotes/dashes and collapsed whitespace, plus a map back to original offsets."""
    out, idx = [], []
    prev_space = True
    for i, ch in enumerate(text):
        ch = unicodedata.normalize("NFKC", ch).translate(_QUOTES).lower()
        for c in ch:
            if c.isspace():
                if prev_space:
                    continue
                c = " "
                prev_space = True
            else:
                prev_space = False
            out.append(c)
            idx.append(i)
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def normalize(text: str) -> str:
    return _norm_with_map(text)[0]


def locate_quote(quote: str, passage: str, min_ratio: float = 0.9) -> tuple[int, int, float] | None:
    """Find `quote` in `passage`. Returns (start, end, similarity) in passage offsets, or None.

    Exact match after normalising quotes, dashes, case and whitespace first; then a fuzzy match over windows of
    the same length (catches a dropped comma or a model 'fixing' a typo), accepted only at >= min_ratio.
    An ellipsis in the quote ('A ... B') is matched piece by piece.
    """
    q = normalize(quote).strip(" \"'.")
    if len(q) < 12:
        return None
    p, pmap = _norm_with_map(passage)
    if not pmap:
        return None
    if "..." in q or "\u2026" in q:
        parts = [x.strip(" \"'.") for x in re.split(r"\.\.\.|\u2026", q) if len(x.strip()) >= 8]
        spans, pos = [], 0
        for part in parts:
            j = p.find(part, pos)
            if j < 0:
                return None
            spans.append((j, j + len(part)))
            pos = j + len(part)
        if not spans:
            return None
        return pmap[spans[0][0]], pmap[spans[-1][1] - 1] + 1, 1.0
    j = p.find(q)
    if j >= 0:
        return pmap[j], pmap[j + len(q) - 1] + 1, 1.0
    if len(q) > len(p) + 10:
        return None
    # fuzzy: slide a window of the quote's length over the passage, anchored on word starts
    best = (0.0, -1, -1)
    starts = [0] + [m.end() for m in re.finditer(" ", p)]
    sm = SequenceMatcher(autojunk=False)
    sm.set_seq2(q)
    for s in starts:
        for width in (len(q), int(len(q) * 0.95), int(len(q) * 1.05)):
            window = p[s:s + width]
            if len(window) < len(q) * 0.85:
                continue
            sm.set_seq1(window)
            if sm.real_quick_ratio() < min_ratio or sm.quick_ratio() < min_ratio:
                continue
            r = sm.ratio()
            if r > best[0]:
                best = (r, s, s + len(window))
    if best[0] >= min_ratio:
        s, e = best[1], best[2]
        return pmap[s], pmap[min(e, len(pmap)) - 1] + 1, round(best[0], 3)
    return None


def expand_to_sentence(passage: str, start: int, end: int) -> tuple[int, int]:
    for s, e in split_sentences(passage):
        if s <= start < e:
            return s, max(e, end)
    return start, end


def truncate(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"
