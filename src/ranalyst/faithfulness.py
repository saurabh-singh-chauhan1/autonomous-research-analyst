"""Citation-faithfulness scoring: is each report sentence supported by the passages it cites?

Every sentence of the report is scored against the evidence behind its citations: the quote of each cited
claim, and the passage around it. Code checks (deterministic, always on):

- numbers: every number in the sentence must appear in the cited evidence (rounding and %/fraction allowed).
  One missing number caps the score at 0.3; this is the most common way a fluent report goes wrong.
- names: capitalised names in the sentence (companies, places, products) must appear in the evidence.
- coverage: the share of the sentence's content words found in the evidence (stemmed). Connective and
  hedging words ("according", "however", "compared") don't count against it.
- negation: a negation in the sentence that is not in the evidence (or the reverse) halves the score.
- citation precision: each citation must share content with its sentence; citations that do not are listed.

Optionally a judge model (one batched call, light model) labels each sentence supported / partial /
unsupported / contradicted against the same quotes; the final score averages the two, and a 'contradicted'
label caps it at 0.1. Verdicts: >= 0.75 supported, >= ANALYST_MIN_FAITHFULNESS partial, else unsupported.
Unsupported sentences go to the Editor; if still unsupported they are removed (and listed in the report).
"""

from __future__ import annotations

import re

from .models import Claim, Faithfulness, Passage, ReportSentence
from .text import STOP, content_words, numbers, number_matches, sentences, stem

FREE_WORDS = content_words("""according report reports reported says said stated states state notes noted note suggests
suggest suggesting shows show showing indicates indicate found finds while whereas however although though compared
compare comparison both either neither each also overall respectively instead rather than meanwhile whose which whom
company companies firm source sources data figure figures study studies paper analysis analyst analysts research
estimate estimates estimated expects expected around about approximately roughly nearly almost least most more less
higher lower larger smaller bigger greater fewer better worse strong strongly weak weaker leading lead leads main key
significant significantly notable notably important especially particularly mainly mostly largely currently recent
recently today now still already yet total totals combined respective claims claim term terms one two three disagree
disagrees differ differs contrast contrasts versus vs against aim aims aiming due set sets plan plans planned
expect expects reach reaches reached last lasted lasting kept keep keeps retain retained best placed positioned
strongest stronger ahead advantage advantages edge favour favours favor favors evidence suggest overall appears
position positions candidate option options available enough decide decides decisive clear clearly single
superior winner""")
POLARITY = [({"more", "higher", "above", "greater", "increase", "increased", "rose", "rise", "rising", "grew", "up", "exceed",
              "exceeds", "larger", "bigger", "cheaper"},
             {"less", "lower", "below", "fewer", "decrease", "decreased", "fell", "fall", "falling", "declined", "down",
              "smaller", "costlier"})]
NEGATION = re.compile(r"\b(not|no|never|none|without|cannot|can't|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|"
                      r"neither|nor|fails?|failed|lack|lacks|unable)\b", re.I)
_NAME = re.compile(r"\b([A-Z][a-z]+(?:[A-Z][a-z]+)*|[A-Z]{2,}[a-z]*|[A-Z][a-z]*\d[\w-]*)\b")

STARTERS = set("""despite although though while because since unlike like given as in on for by with after before
during unless whereas yet thus hence therefore meanwhile instead overall together combined taken among across within
nevertheless nonetheless furthermore moreover additionally however similarly likewise conversely finally first second
third lastly today currently recently historically""".split())

JUDGE_WEIGHT = {"supported": 1.0, "partial": 0.6, "unsupported": 0.15, "contradicted": 0.0}


def _at_start(text: str, i: int) -> bool:
    before = text[:i].rstrip()
    return not before or before[-1] in ".!?:\"'(\n-"


def mid_sentence_names(texts) -> set[str]:
    """Capitalised words seen inside sentences (not as their first word): the run's known names."""
    return {m.group(1).lower() for t in texts for m in _NAME.finditer(t) if not _at_start(t, m.start())}


def _names(text: str, known: set[str] | None = None) -> set[str]:
    out = set()
    for m in _NAME.finditer(text):
        w = m.group(1)
        if _at_start(text, m.start()):
            if w.lower() in STARTERS or w.lower() in STOP or stem(w.lower()) in FREE_WORDS:
                continue  # an ordinary word capitalised because it starts the sentence
            nxt = re.match(r"\s+([A-Z])", text[m.end():])
            if known is not None and w[1:].islower() and not nxt and w.lower() not in known:
                continue  # 'Growth is driven by ...': never written as a name anywhere in the run
        if len(w) > 2 and w.lower() not in ("the", "this", "these", "those", "its", "their", "both", "while"):
            out.add(w.lower())
    return out


def evidence_for(cites: list[str], claims: dict[str, Claim], passages: dict[str, Passage],
                 titles: dict[str, str] | None = None) -> tuple[str, str]:
    """(quotes, wider context) for a list of claim ids. The context includes the source's title, so 'Revenue rose
    31%' from 'Halden Cells Annual Report 2025' can support a sentence that names Halden."""
    quotes, context = [], []
    for cid in cites:
        c = claims.get(cid)
        if c is None:
            continue
        quotes.append(c.quote)
        p = passages.get(c.passage_id)
        context.append(((titles or {}).get(c.source_id, "") + "\n") + (p.text if p else c.quote))
    return " \n".join(quotes), " \n".join(context)


# words that end the clause a negation applies to ('No one was injured in the fire, which destroyed ...')
_CLAUSE_END = {"but", "while", "whereas", "although", "though", "however", "which", "who", "whose", "and", "so",
               "because", "since", "after", "before", "when"}


def _neg_clauses(text: str) -> list[set[str]]:
    """The (up to 4) content words each negation word applies to: 'No one was injured in the fire' -> {one, injur, fire}."""
    toks = re.findall(r"[\w'’-]+|[.;:!?\n]", text)   # a line break ends a clause (quotes are joined by one)
    out = []
    for i, t in enumerate(toks):
        if not NEGATION.fullmatch(t):
            continue
        words: set[str] = set()
        n = 0
        for u in toks[i + 1:]:
            if u in ".;:!?\n" or u.lower() in _CLAUSE_END or n >= 4:
                break
            cw = content_words(u)
            words |= cw
            n += bool(cw)
        if words:
            out.append(words)
    return out


def _about(clause: set[str], words: set[str]) -> bool:
    k = len(clause & words)
    return k >= min(2, len(clause)) and k / len(clause) >= 0.5


def negation_mismatch(text: str, evidence: str) -> bool:
    """True when the sentence states positively what an evidence sentence negates, or the other way round
    ('has already produced cells' vs 'has not yet produced cells'). Only the negated clause is compared, so
    a sentence that leaves out an unrelated negated clause ('... which is not yet operating') is not penalized."""
    s_cl, sw = _neg_clauses(text), content_words(text)
    for q in sentences(evidence):
        q_cl, qw = _neg_clauses(q), content_words(q)
        if any(_about(c, sw) and not any(c & d for d in s_cl) for c in q_cl):
            return True
        if any(_about(c, qw) and not any(c & d for d in q_cl) for c in s_cl):
            return True
    return False


def _demonym_roots(name: str) -> list[str]:
    """'indian' -> 'india', 'chinese' -> 'china', 'veltrian' -> 'veltria': the adjective names the same place."""
    roots = []
    if name.endswith("n") and len(name) > 4:
        roots.append(name[:-1])
    if name.endswith("ese") and len(name) > 5:
        roots += [name[:-3], name[:-3] + "a"]
    return [r for r in roots if len(r) >= 4]


def lexical_score(text: str, cites: list[str], claims: dict[str, Claim], passages: dict[str, Passage],
                  titles: dict[str, str] | None = None) -> tuple[float, list[str], list[str]]:
    """(score 0-1, reasons, irrelevant cite ids)."""
    quotes, context = evidence_for(cites, claims, passages, titles)
    if not quotes:
        return 0.0, ["no valid citation"], []
    reasons: list[str] = []
    ev_pool = numbers(context)
    missing = [v for v in numbers(text) if not number_matches(v, ev_pool)]
    ev_words = content_words(context) | content_words(" ".join(claims[c].text for c in cites if c in claims))
    words = content_words(text) - FREE_WORDS
    coverage = len(words & ev_words) / len(words) if words else 1.0
    # a paraphrase leaves some words out of the evidence: 85% coverage already counts as full
    score = min(1.0, coverage / 0.85)
    if coverage < 0.999:
        absent = sorted(words - ev_words)[:6]
        if coverage < 0.75:
            reasons.append(f"{coverage:.0%} of its words are in the cited evidence (missing: {', '.join(absent)})")
    known = mid_sentence_names([c.text for c in claims.values()] + [c.quote for c in claims.values()] + [context])
    low = context.lower()
    names_missing = [n for n in _names(text, known) if n not in low and not (content_words(n) <= ev_words)
                     and not any(r in low for r in _demonym_roots(n))]
    if names_missing:
        score *= 0.6
        reasons.append("name(s) not in the evidence: " + ", ".join(sorted(names_missing)[:4]))
    if negation_mismatch(text, quotes):
        score *= 0.5
        reasons.append("negation differs from the evidence")
    elif any((c - FREE_WORDS) and not (c - FREE_WORDS) & ev_words for c in _neg_clauses(text)):
        # 'they use no cobalt': a negative is a claim too, and the evidence must at least mention it
        score *= 0.5
        reasons.append("states a negative the evidence does not mention")
    sw, qw = set(re.findall(r"[a-z]+", text.lower())), set(re.findall(r"[a-z]+", context.lower()))
    for up, down in POLARITY:
        if (sw & up and qw & down and not qw & up) or (sw & down and qw & up and not qw & down):
            score *= 0.5
            reasons.append("direction (more/less, rose/fell) differs from the evidence")
    if missing:
        score = min(score, 0.3)
        reasons.append("number(s) not in the cited evidence: " + ", ".join(f"{v:g}" for v in missing[:4]))
    irrelevant = []
    for cid in cites:
        c = claims.get(cid)
        if c is None:
            continue
        own = content_words(c.quote) | content_words(c.text)
        shares_num = any(number_matches(v, numbers(c.quote)) for v in numbers(text))
        if not (len(words & own) >= 2 or shares_num or (words and len(words & own) / len(words) >= 0.3)):
            irrelevant.append(cid)
    if irrelevant and len(irrelevant) == len([c for c in cites if c in claims]):
        score *= 0.5
        reasons.append("no cited claim is about this sentence")
    return round(max(0.0, min(1.0, score)), 3), reasons, irrelevant


def score_sentence(s: ReportSentence, claims: dict[str, Claim], passages: dict[str, Passage], min_ok: float,
                   judge_label: str = "", titles: dict[str, str] | None = None) -> ReportSentence:
    valid = [c for c in s.cites if c in claims]
    if not valid:
        return s.model_copy(update={"cites": [], "score": 0.0, "verdict": "uncited",
                                    "reasons": ["no valid citation" + (f" ({', '.join(s.cites)} unknown)" if s.cites else "")]})
    lex, reasons, _ = lexical_score(s.text, valid, claims, passages, titles)
    score = lex
    if judge_label:
        score = 0.5 * lex + 0.5 * JUDGE_WEIGHT.get(judge_label, 0.5)
        if judge_label == "contradicted":
            score = min(score, 0.1)
            reasons = [*reasons, "judge: contradicted by the evidence"]
        elif judge_label == "unsupported":
            reasons = [*reasons, "judge: not supported by the evidence"]
        if any(r.startswith("number(s)") for r in reasons):
            score = min(score, 0.3)
    verdict = "supported" if score >= 0.75 else "partial" if score >= min_ok else "unsupported"
    return s.model_copy(update={"cites": valid, "score": round(score, 3), "verdict": verdict, "reasons": reasons,
                                "judge": judge_label})


def summarize(sentences: list[ReportSentence], removed: int, claims: dict[str, Claim], passages: dict[str, Passage],
              judge: bool, titles: dict[str, str] | None = None) -> Faithfulness:
    n = len(sentences)
    if not n:
        return Faithfulness(removed=removed, judge=judge)
    cites = relevant = 0
    for s in sentences:
        if not s.cites:
            continue
        _, _, irrelevant = lexical_score(s.text, s.cites, claims, passages, titles)
        cites += len(s.cites)
        relevant += len(s.cites) - len(irrelevant)
    return Faithfulness(
        sentences=n,
        supported=sum(s.verdict == "supported" for s in sentences),
        partial=sum(s.verdict == "partial" for s in sentences),
        unsupported=sum(s.verdict in ("unsupported", "uncited") for s in sentences),
        removed=removed,
        mean_score=round(sum(s.score for s in sentences) / n, 3),
        citation_precision=round(relevant / cites, 3) if cites else 0.0,
        cited_share=round(sum(bool(s.cites) for s in sentences) / n, 3),
        judge=judge,
    )
