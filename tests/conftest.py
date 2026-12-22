from __future__ import annotations

import re
from dataclasses import replace

import pytest

from ranalyst.config import Settings
from ranalyst.llm import QuotaExhausted
from ranalyst.models import (ChartOut, ChartPointOut, ClaimOut, CritiqueOut, ConflictOut, DraftOut, EditItemOut,
                             EditOut, FindingOut, JudgeItemOut, JudgeOut, ParagraphOut, PlanOut, SectionOut,
                             SentenceOut, SlideOut, SubQuestionOut)
from ranalyst.text import sentences


@pytest.fixture
def cfg(tmp_path) -> Settings:
    return replace(Settings(), provider="none", data_dir=tmp_path / "data", retrieval="bm25", cache_enabled=False,
                   sources=("web", "news", "wikipedia", "arxiv", "openalex", "library"), max_calls=0)


class FakeLLM:
    """Scripted model: answers by schema, using ids and text it finds in the prompt (like a real model would)."""

    def __init__(self, fail_on: str | None = None):
        self.calls: list[str] = []
        self.fail_on = fail_on
        self.research_round: dict[str, int] = {}

    def structured(self, *, system, prompt, schema, effort="medium", max_tokens=16000, images=None):
        name = schema.__name__
        self.calls.append(name)
        if self.fail_on == name:
            raise QuotaExhausted("Daily free-tier quota is used up (test).")
        return getattr(self, "_" + name)(prompt)

    # -- planner
    def _PlanOut(self, prompt):
        return PlanOut(title="Grid storage makers in Veltria", scope="Three makers, grid storage only.",
                       entities=["Brightcell Energy", "Halden Cells", "Orrin Batteries"],
                       subquestions=[
                           SubQuestionOut(question="What capacity and grid contracts does Halden Cells have?",
                                          why="Core evidence", queries=["Halden Cells capacity", "Halden tender"],
                                          sources=["web", "library", "bogus"]),
                           SubQuestionOut(question="What capacity and grid contracts does Brightcell Energy have?",
                                          why="Core evidence", queries=["Brightcell capacity Morrow", "Brightcell tender"],
                                          sources=["web", "news"]),
                           SubQuestionOut(question="What capacity and grid contracts does Brightcell Energy have??",
                                          why="duplicate", queries=["x"], sources=["web"]),
                           SubQuestionOut(question="How do sodium-ion and LFP cells compare for grid storage?",
                                          why="Technology", queries=["sodium-ion LFP cycles cost"],
                                          sources=["arxiv", "openalex"]),
                       ])

    # -- researcher
    def _FindingOut(self, prompt):
        sq = re.search(r"Sub-question (Q\d+)", prompt).group(1)
        rnd = self.research_round[sq] = self.research_round.get(sq, 0) + 1
        passages = re.findall(r"\[(s[0-9a-f]{5}\.p\d+)\][^\n]*\n<<<\n(.*?)\n>>>", prompt, re.S)
        claims = []
        for pid, text in passages[: 3 if rnd == 1 else 5]:
            sents = [x for x in sentences(text) if len(x.split()) >= 7]
            if sents:
                quote = sents[0] if rnd == 1 else sents[-1]
                claims.append(ClaimOut(text=quote.rstrip("."), passage_id=pid, quote=quote))
        if passages:
            pid, text = passages[0]
            claims.append(ClaimOut(text="Halden will triple output next year", passage_id=pid,
                                   quote="Halden will triple output next year, said the chief executive."))
            first = [x for x in sentences(text) if len(x.split()) >= 7][:1]
            if first:
                claims.append(ClaimOut(text=first[0] + " It reached 987 GWh.", passage_id=pid, quote=first[0]))
        gaps = ["delivery dates for the tender"] if sq == "Q1" and rnd == 1 else []
        return FindingOut(claims=claims, answer=f"Answer for {sq}.", gaps=gaps,
                          follow_up_queries=["Halden delivery schedule tender"] if gaps else [])

    # -- fact checker
    def _CritiqueOut(self, prompt):
        ids = re.findall(r"^\[(Q\d+c\d+)\]", prompt, re.M)
        out = CritiqueOut(notes=["Several claims come from one official source."])
        if len(ids) >= 2:
            out.conflicts.append(ConflictOut(claim_a=ids[0], claim_b="Q9c9", explanation="bogus id"))
            out.conflicts.append(ConflictOut(claim_a=ids[0], claim_b=ids[0], explanation="same claim"))
        return out

    # -- writer
    def _DraftOut(self, prompt):
        rows = re.findall(r"^\[(Q\d+c\d+)\] \((\w+)\) (.+)$", prompt, re.M)
        by_sq: dict[str, list] = {}
        for cid, _, text in rows:
            by_sq.setdefault(cid.split("c")[0], []).append((cid, text))
        sections = []
        for sq, items in by_sq.items():
            sents = [SentenceOut(text=t.strip(), cites=[c]) for c, t in items[:3]]
            sections.append(SectionOut(heading=f"Findings {sq}", subq_id=sq, paragraphs=[ParagraphOut(sentences=sents)]))
        cid0, text0 = rows[0][0], rows[0][2]
        bad = SentenceOut(text="Halden Cells shipped 987 GWh to VeltGrid in 2019.", cites=[cid0])
        sections[0].paragraphs[0].sentences.append(bad)
        summary = [SentenceOut(text=rows[0][2], cites=[cid0]), SentenceOut(text="Nothing cites this.", cites=["Q7c7"])]
        nums = [(c, re.findall(r"\d+(?:\.\d+)?", t)) for c, t, in [(r[0], r[2]) for r in rows]]
        pts = [ChartPointOut(label=c, value=float(n[0]), claim_id=c) for c, n in nums if n][:2]
        pts.append(ChartPointOut(label="made up", value=12345.0, claim_id=cid0))
        return DraftOut(title="Who is best placed", summary=summary, sections=sections,
                        charts=[ChartOut(title="Numbers", unit="", points=pts)],
                        slides=[SlideOut(title="Key points", bullets=[SentenceOut(text=text0, cites=[cid0])])])

    # -- judge and editor
    def _JudgeOut(self, prompt):
        ids = re.findall(r"^(s\d+): (.*)$", prompt, re.M)
        return JudgeOut(items=[JudgeItemOut(id=i, label="unsupported" if "987" in t else "supported") for i, t in ids])

    def _EditOut(self, prompt):
        edits = []
        for row in prompt.split("\n\n"):
            sid = re.match(r"(s\d+): ", row).group(1)
            m = re.search(r"cited evidence:\n\s+\[(Q\d+c\d+)\] (.*?) \| quote", row)
            if m:
                edits.append(EditItemOut(id=sid, action="rewrite", text=m.group(2).strip(), cites=[m.group(1)]))
            else:
                edits.append(EditItemOut(id=sid, action="delete"))
        return EditOut(edits=edits)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
