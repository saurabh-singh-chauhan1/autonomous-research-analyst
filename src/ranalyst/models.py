"""Data types. Two kinds live here:

- what the agents return (`*Out` schemas, sent to the model as structured-output schemas, so kept small), and
- what the pipeline keeps (Source, Passage, Claim, ReportSentence, Report): built and checked in code.
"""

from __future__ import annotations

import re

from typing import Literal

from pydantic import BaseModel, Field

SourceKind = Literal["web", "news", "wikipedia", "arxiv", "openalex", "scholar", "library", "demo"]
Support = Literal["corroborated", "single", "contested", "weak"]
Verdict = Literal["supported", "partial", "unsupported", "uncited"]


# =========================================================================== agent outputs
class SubQuestionOut(BaseModel):
    question: str = Field(description="One focused, answerable research question.")
    why: str = Field(description="Why answering it matters for the main question (one sentence).")
    queries: list[str] = Field(description="2-3 search-engine queries, short and keyword-style, varied wording.")
    sources: list[str] = Field(description="Which of the offered source kinds suit it best.")


class PlanOut(BaseModel):
    title: str = Field(description="A short report title.")
    scope: str = Field(description="One or two sentences: what the report will and will not cover.")
    entities: list[str] = Field(default_factory=list,
                                description="Things being compared, if the question compares (companies, options).")
    subquestions: list[SubQuestionOut]


class ClaimOut(BaseModel):
    text: str = Field(description="One atomic factual statement, in your own words, fully supported by the quote.")
    passage_id: str = Field(description="Id of the passage the quote comes from, e.g. 's3a1f.p2'.")
    quote: str = Field(description="Exact words copied from that passage (one or two sentences) that prove the claim.")
    as_of: str = Field(default="", description="The date or year the fact refers to, if stated.")


class FindingOut(BaseModel):
    claims: list[ClaimOut]
    answer: str = Field(description="2-3 sentence answer to the sub-question from these claims only.")
    gaps: list[str] = Field(default_factory=list,
                            description="What is still missing or only weakly supported. Empty if well covered.")
    follow_up_queries: list[str] = Field(default_factory=list, description="Up to 3 search queries that would fill the gaps.")


class ConflictOut(BaseModel):
    claim_a: str
    claim_b: str
    explanation: str = Field(description="What exactly disagrees (numbers, dates, direction).")
    likely_right: Literal["a", "b", "both_partly", "unclear"] = "unclear"
    reason: str = Field(default="", description="Why, using source type, date and corroboration.")


class CritiqueOut(BaseModel):
    conflicts: list[ConflictOut] = Field(default_factory=list)
    corroborations: list[list[str]] = Field(default_factory=list,
                                            description="Groups of claim ids from different sources stating the same fact.")
    weak: list[str] = Field(default_factory=list,
                            description="Claim ids that are opinion, marketing, speculation or clearly outdated.")
    notes: list[str] = Field(default_factory=list, description="At most 3 short notes on overall evidence quality.")


class SentenceOut(BaseModel):
    text: str = Field(description="One sentence. Must be fully supported by the cited claims.")
    cites: list[str] = Field(description="Ids of the claims that support this sentence, e.g. ['Q1c2'].")


class ParagraphOut(BaseModel):
    sentences: list[SentenceOut]


class SectionOut(BaseModel):
    heading: str
    subq_id: str = Field(default="", description="The sub-question this section answers (e.g. 'Q2'), if any.")
    paragraphs: list[ParagraphOut]


class ChartPointOut(BaseModel):
    label: str
    value: float
    claim_id: str = Field(description="The claim whose quote contains this exact number.")


class ChartOut(BaseModel):
    title: str
    kind: Literal["bar", "line"] = "bar"
    unit: str = ""
    points: list[ChartPointOut]


class SlideOut(BaseModel):
    title: str
    bullets: list[SentenceOut]


class DraftOut(BaseModel):
    title: str
    summary: list[SentenceOut] = Field(description="Executive summary: 3-5 sentences, each with citations.")
    sections: list[SectionOut]
    disagreements: list[SentenceOut] = Field(default_factory=list,
                                             description="Where sources disagree: cite both sides in each sentence.")
    charts: list[ChartOut] = Field(default_factory=list,
                                   description="0-2 charts, only from numbers that appear in the cited claims' quotes.")
    slides: list[SlideOut] = Field(default_factory=list, description="A 5-8 slide outline of the report.")


class JudgeItemOut(BaseModel):
    id: str
    label: Literal["supported", "partial", "unsupported", "contradicted"]
    note: str = ""


class JudgeOut(BaseModel):
    items: list[JudgeItemOut]


class EditItemOut(BaseModel):
    id: str
    action: Literal["rewrite", "delete"]
    text: str = Field(default="", description="The corrected sentence (for rewrite).")
    cites: list[str] = Field(default_factory=list)


class EditOut(BaseModel):
    edits: list[EditItemOut]


# =========================================================================== pipeline records
class SubQuestion(BaseModel):
    id: str
    question: str
    why: str = ""
    queries: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    question: str
    title: str
    scope: str = ""
    entities: list[str] = Field(default_factory=list)
    subquestions: list[SubQuestion]
    method: str = "model"  # model | template


_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


class Source(BaseModel):
    id: str              # stable: hash of the normalised URL
    url: str
    title: str
    kind: str
    domain: str = ""
    published: str = ""  # ISO date or year when known
    authors: list[str] = Field(default_factory=list)
    quality: float = 0.5
    quality_notes: list[str] = Field(default_factory=list)
    chars: int = 0
    removed_lines: list[str] = Field(default_factory=list)  # instruction-like lines stripped from the page
    page_starts: list[int] = Field(default_factory=list)     # PDFs: character offset where each page starts
    extra: dict = Field(default_factory=dict)

    def label(self) -> str:
        """Title plus publication date ('... (January 2026)'): the date is evidence too, for 'in January 2026'."""
        m = re.match(r"(\d{4})(?:-(\d{2}))?", self.published or "")
        if not m:
            return self.title
        month = _MONTHS[int(m.group(2)) - 1] + " " if m.group(2) and 1 <= int(m.group(2)) <= 12 else ""
        return f"{self.title} ({month}{m.group(1)})"

    def page_of(self, offset: int) -> int | None:
        if not self.page_starts:
            return None
        page = 1
        for i, s in enumerate(self.page_starts):
            if offset >= s:
                page = i + 1
        return page


class Passage(BaseModel):
    id: str              # "<source id>.p<n>"
    source_id: str
    start: int           # offsets into the source text
    end: int
    text: str


class Claim(BaseModel):
    id: str              # "Q2c3"
    subq_id: str
    text: str
    passage_id: str
    source_id: str
    quote: str           # exactly as it appears in the source (copied from the passage by offsets)
    start: int           # offsets into the source text
    end: int
    as_of: str = ""
    match: float = 1.0   # quote similarity (1.0 = exact)
    round: int = 1
    support: Support = "single"
    corroborated_by: list[str] = Field(default_factory=list)
    conflicts_with: list[str] = Field(default_factory=list)


class RejectedClaim(BaseModel):
    subq_id: str
    text: str
    quote: str = ""
    passage_id: str = ""
    reason: str


class Conflict(BaseModel):
    a: str
    b: str
    explanation: str
    likely_right: str = "unclear"
    reason: str = ""
    found_by: str = "model"  # model | code


class SubQStatus(BaseModel):
    subq_id: str
    rounds: int = 0
    claims: int = 0
    domains: int = 0
    sources: int = 0
    new_last_round: int = 0
    gaps: list[str] = Field(default_factory=list)
    follow_up: list[str] = Field(default_factory=list)
    answer: str = ""
    done: bool = False
    reason: str = ""


class ReportSentence(BaseModel):
    id: str              # "s12"
    text: str
    cites: list[str] = Field(default_factory=list)
    score: float = 0.0
    verdict: Verdict = "uncited"
    reasons: list[str] = Field(default_factory=list)
    judge: str = ""      # model judge label, if a judge ran
    edited: bool = False


class Section(BaseModel):
    heading: str
    subq_id: str = ""
    paragraphs: list[list[ReportSentence]]


class ChartPoint(BaseModel):
    label: str
    value: float
    claim_id: str


class Chart(BaseModel):
    title: str
    kind: str = "bar"
    unit: str = ""
    points: list[ChartPoint]
    dropped: int = 0     # points whose number was not found in the cited claim's quote


class Slide(BaseModel):
    title: str
    bullets: list[ReportSentence]


class Faithfulness(BaseModel):
    sentences: int = 0
    supported: int = 0
    partial: int = 0
    unsupported: int = 0
    removed: int = 0
    mean_score: float = 0.0
    citation_precision: float = 0.0  # cites that actually support their sentence
    cited_share: float = 0.0         # sentences carrying at least one citation
    judge: bool = False


class Report(BaseModel):
    run_id: str
    question: str
    title: str
    created: str
    summary: list[ReportSentence]
    sections: list[Section]
    disagreements: list[ReportSentence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    charts: list[Chart] = Field(default_factory=list)
    slides: list[Slide] = Field(default_factory=list)
    removed: list[ReportSentence] = Field(default_factory=list)
    faithfulness: Faithfulness = Field(default_factory=Faithfulness)
    method: str = "model"  # model | extractive
    stats: dict = Field(default_factory=dict)

    def all_sentences(self) -> list[ReportSentence]:
        out = list(self.summary)
        for sec in self.sections:
            for para in sec.paragraphs:
                out.extend(para)
        out.extend(self.disagreements)
        return out
