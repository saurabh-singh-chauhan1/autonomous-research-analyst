"""Writer: the long-form report, executive summary, disagreements, charts and slide outline, in one call.

The writer sees only verified claims (with their support status and source metadata), never raw pages, and
must cite claim ids in every sentence. Code then turns the draft into the report: unknown citations are
dropped, chart points are kept only if their number is in the cited claim's quote, and every sentence is
scored for faithfulness (faithfulness.py).
Without a model the report is assembled from the verified claims themselves (extractive mode).
"""

from __future__ import annotations

import re

from ..llm import LLM
from ..models import (Chart, ChartPoint, Claim, Conflict, DraftOut, Plan, ReportSentence, Section, SentenceOut, Slide,
                      Source, SubQStatus)
from ..text import numbers, number_matches, truncate

SYSTEM = """You are the lead writer of a research team. Write a decision-ready research report that answers the
user's question, using ONLY the verified claims provided.

Citations (strict):
- Every sentence cites one or more claim ids from the list, e.g. cites: ["Q2c1", "Q3c4"].
- A sentence may only say what its cited claims say. Do not add numbers, names, dates or causes that are not in
  them. Do not round numbers differently. Combining two cited claims in one sentence is fine.
- Claims marked 'single' come from one source: attribute them ("according to the company's press release").
  Claims marked 'contested' disagree with another claim: present both sides with both citations, in the
  disagreements list. Claims marked 'weak' (marketing, opinion, outdated) may only be mentioned as such.

Structure:
- title: short and specific.
- summary: 3-5 sentences. The FIRST sentence answers the question: which option the evidence favours and on
  what grounds (cite the claims behind those grounds), or plainly that the evidence is not enough to decide.
  Then the key reasons, then the main caveat. No two sentences may say the same thing.
- sections: one per sub-question (use its id in subq_id), heading in plain words, 1-3 short paragraphs.
  Lead with the finding, then the evidence. Prefer specific numbers.
- disagreements: one sentence per real conflict, citing both sides and saying which is better supported and why.
- charts: up to 2 charts of directly comparable numbers (same unit, same metric), each point citing the claim
  whose quote contains that exact number. No chart if nothing is comparable.
- slides: 5-8 slides (title + 2-4 short bullet sentences, each with citations) a presenter could use.

Plain, precise English. No hype, no filler, no advice beyond what the evidence supports."""


def format_evidence(plan: Plan, claims: list[Claim], sources: dict[str, Source], status: dict[str, SubQStatus],
                    conflicts: list[Conflict]) -> str:
    parts = []
    for sq in plan.subquestions:
        st = status.get(sq.id)
        parts.append(f"## {sq.id}: {sq.question}" + (f"\nResearcher's answer: {st.answer}" if st and st.answer else ""))
        for c in [c for c in claims if c.subq_id == sq.id]:
            s = sources[c.source_id]
            parts.append(f"[{c.id}] ({c.support}) {c.text}\n    quote: \"{truncate(c.quote, 260)}\"\n"
                         f"    source: {s.kind}, {s.domain}, {s.published or 'n.d.'}, quality {s.quality:.2f}"
                         f"{' (' + ', '.join(s.quality_notes) + ')' if s.quality_notes else ''}")
    if conflicts:
        parts.append("## Conflicts found by the fact checker")
        for x in conflicts:
            parts.append(f"- {x.a} vs {x.b}: {x.explanation} (likely right: {x.likely_right}; {x.reason})")
    return "\n".join(parts)


def write(plan: Plan, claims: list[Claim], sources: dict[str, Source], status: dict[str, SubQStatus],
          conflicts: list[Conflict], llm: LLM | None) -> tuple[DraftOut, str]:
    if llm is None or not claims:
        return extractive_draft(plan, claims, sources, conflicts), "extractive"
    prompt = (f"Question: {plan.question}\nScope: {plan.scope}\n"
              + (f"Being compared: {', '.join(plan.entities)}\n" if plan.entities else "")
              + f"\nVerified claims by sub-question:\n\n{format_evidence(plan, claims, sources, status, conflicts)}")
    draft = llm.structured(system=SYSTEM, prompt=prompt, schema=DraftOut, effort="high", max_tokens=12000)
    return draft, "model"


_RANK = {"corroborated": 0, "single": 1, "contested": 2, "weak": 3}


def extractive_draft(plan: Plan, claims: list[Claim], sources: dict[str, Source], conflicts: list[Conflict]) -> DraftOut:
    def best(cs: list[Claim]) -> list[Claim]:
        return sorted(cs, key=lambda c: (_RANK[c.support], -sources[c.source_id].quality))

    summary, sections, slides = [], [], []
    used: set[str] = set()
    for sq in plan.subquestions:
        mine = best([c for c in claims if c.subq_id == sq.id and c.support != "weak"])
        if not mine:
            continue
        lead = next((c for c in mine if c.id not in used and not (set(c.corroborated_by) & used)
                     and c.quote not in {x.quote for x in claims if x.id in used}), None)
        if lead is not None:
            used.add(lead.id)
            summary.append(SentenceOut(text=lead.text, cites=[lead.id]))
        paras = [[SentenceOut(text=c.text, cites=[c.id]) for c in mine[i:i + 3]] for i in range(0, min(len(mine), 6), 3)]
        sections.append({"heading": sq.question, "subq_id": sq.id, "paragraphs": [{"sentences": p} for p in paras]})
        slides.append({"title": truncate(sq.question, 70), "bullets": [s.model_dump() for s in paras[0][:3]]})
    by_id = {c.id: c for c in claims}
    disagreements = []
    for x in conflicts:
        if x.a in by_id and x.b in by_id and not (x.likely_right == "both_partly" and x.found_by == "code"):
            a, b = by_id[x.a], by_id[x.b]
            disagreements.append(SentenceOut(text=f"{a.text.strip().rstrip('.')}; by contrast, {_lower_first(b.text)}.",
                                             cites=[a.id, b.id]))
    return DraftOut.model_validate({"title": plan.title, "summary": [s.model_dump() for s in summary[:5]],
                                    "sections": sections, "disagreements": [d.model_dump() for d in disagreements],
                                    "charts": [], "slides": slides})


def _lower_first(t: str) -> str:
    t = t.strip().rstrip(".")
    if len(t) > 1 and t[0].isupper() and not t[1].isupper() and t.split()[0].lower() in ("the", "a", "an", "in", "at",
                                                                                     "about", "as", "under", "after"):
        return t[0].lower() + t[1:]
    return t


# --------------------------------------------------------------------------- draft -> report parts
_CITE_ID = re.compile(r"\b(Q\d+c\d+)\b")
_CITE_MARKUP = re.compile(r"\s*(?:\(?\s*cites?\s*[:=]\s*\[[^\]]*\]\s*\)?|\[\s*(?:Q\d+c\d+\s*,?\s*)+\]|"
                          r"\(\s*(?:Q\d+c\d+\s*,?\s*)+\))", re.I)


def clean_sentence(text: str, cites: list[str]) -> tuple[str, list[str]]:
    """Light models sometimes write the citations into the sentence ('... 2026. cites: ["Q1c1"]' or '[Q1c1]').
    Strip that markup from the text and use the ids as citations if the cites field is empty."""
    found = _CITE_ID.findall(" ".join(m.group(0) for m in _CITE_MARKUP.finditer(text)))
    text = re.sub(r"\s+([.,;:])", r"\1", _CITE_MARKUP.sub("", text)).strip()
    ids = [c.strip() for c in cites if c.strip()] or found
    return text, list(dict.fromkeys(ids))


class Numberer:
    def __init__(self):
        self.n = 0

    def __call__(self, s: SentenceOut) -> ReportSentence:
        self.n += 1
        text, cites = clean_sentence(s.text, s.cites)
        return ReportSentence(id=f"s{self.n}", text=text, cites=cites)


def to_parts(draft: DraftOut, plan: Plan, claims: dict[str, Claim]):
    num = Numberer()
    summary = [num(s) for s in draft.summary if s.text.strip()]
    sections = []
    valid_subq = {sq.id for sq in plan.subquestions}
    for sec in draft.sections:
        paras = [[num(s) for s in p.sentences if s.text.strip()] for p in sec.paragraphs]
        paras = [p for p in paras if p]
        if paras:
            sections.append(Section(heading=sec.heading.strip() or "Findings",
                                    subq_id=sec.subq_id if sec.subq_id in valid_subq else "", paragraphs=paras))
    disagreements = [num(s) for s in draft.disagreements if s.text.strip()]
    slides = [Slide(title=sl.title.strip(), bullets=[num(b) for b in sl.bullets if b.text.strip()]) for sl in draft.slides]
    charts = [verify_chart(ch, claims) for ch in draft.charts]
    return summary, sections, disagreements, slides, [c for c in charts if c is not None]


def verify_chart(ch, claims: dict[str, Claim]) -> Chart | None:
    kept, dropped = [], 0
    for p in ch.points:
        c = claims.get(p.claim_id)
        if c is None or not number_matches(float(p.value), numbers(c.quote)):
            dropped += 1
            continue
        kept.append(ChartPoint(label=p.label.strip()[:40], value=float(p.value), claim_id=p.claim_id))
    if len(kept) < 2:
        return None
    return Chart(title=ch.title.strip()[:100], kind=ch.kind, unit=ch.unit.strip()[:20], points=kept, dropped=dropped)
