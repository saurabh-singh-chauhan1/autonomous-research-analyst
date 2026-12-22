"""The research run as a LangGraph workflow.

    plan ─ review_plan (optional interrupt) ─┬─ research Q1 ─┐
                                             ├─ research Q2 ─┤     (Send fan-out, in parallel)
                                             └─ research Qn ─┴─ coverage ──(another round for thin ones?)──┐
                                                                    │  ▲                                  │
                                                                    │  └──────── research (follow-up) ◄───┘
                                                                    ▼
                                         fact_check ─ write ─ check ─(unsupported sentences?)─ edit ─ check
                                                                │
                                                                └─ finalize (report, files, database)

- Every sub-question is researched by its own Researcher in parallel (`Send`), and gets follow-up rounds only
  while coverage.py says it needs them (thin evidence or open gaps, new claims still coming, budget left).
- State is checkpointed in SQLite after every step: a run stopped by the free-tier quota or a network error
  resumes where it stopped (`analyst resume <run_id>`), without repeating finished searches or calls.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from . import coverage, faithfulness
from .agents import critic, editor, planner, researcher, writer
from .config import Settings
from .llm import LLM
from .models import (Claim, Conflict, Passage, Plan, RejectedClaim, Report, ReportSentence, Section, Slide, Source,
                     SubQStatus, SubQuestion, Chart)
from .sanitize import clean_question
from .text import jaccard

log = logging.getLogger(__name__)


def _merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class RunState(TypedDict, total=False):
    run_id: str
    question: str
    demo: bool
    review: bool
    fixed_plan: dict     # the weekly mode re-uses the previous run's sub-questions
    plan: dict
    round: int
    status: Annotated[dict, _merge]
    sources: Annotated[dict, _merge]
    passages: Annotated[dict, _merge]
    claims: Annotated[list, operator.add]
    rejected: Annotated[list, operator.add]
    checked: list        # claims after the fact checker (support, corroboration, conflicts)
    conflicts: list
    critic_notes: list
    method: str
    parts: dict          # summary / sections / disagreements / slides / charts while checking and editing
    judge: dict          # sentence id -> judge label
    rejudge: list
    edit_pass: int
    removed: list
    report: dict
    status_text: str
    log: Annotated[list, operator.add]


@dataclass
class Deps:
    cfg: Settings
    get_llm: Callable[[], LLM | None]
    get_connectors: Callable[[bool], dict]
    get_embedder: Callable[[], Any]
    budget_left: Callable[[], int | None]
    texts_dir: Callable[[str], Path]
    library_titles: Callable[[], list[str]]
    save: Callable[[dict, Report], None]


# --------------------------------------------------------------------------- helpers
def claims_of(s: dict, checked: bool = True) -> list[Claim]:
    rows = s.get("checked") if checked and s.get("checked") else s.get("claims", [])
    return [Claim.model_validate(c) for c in rows or []]


def sources_of(s: dict) -> dict[str, Source]:
    return {k: Source.model_validate(v) for k, v in (s.get("sources") or {}).items()}


def passages_of(s: dict) -> dict[str, Passage]:
    return {k: Passage.model_validate(v) for k, v in (s.get("passages") or {}).items()}


def plan_of(s: dict) -> Plan:
    return Plan.model_validate(s["plan"])


def _sentences(parts: dict) -> list[ReportSentence]:
    out = [ReportSentence.model_validate(x) for x in parts.get("summary", [])]
    for sec in parts.get("sections", []):
        for para in sec["paragraphs"]:
            out += [ReportSentence.model_validate(x) for x in para]
    out += [ReportSentence.model_validate(x) for x in parts.get("disagreements", [])]
    return out


def _map_sentences(parts: dict, fn: Callable[[ReportSentence], ReportSentence | None]) -> dict:
    def m(rows):
        out = []
        for x in rows:
            r = fn(ReportSentence.model_validate(x))
            if r is not None:
                out.append(r.model_dump())
        return out

    return {**parts,
            "summary": m(parts.get("summary", [])),
            "sections": [{**sec, "paragraphs": [m(p) for p in sec["paragraphs"]]} for sec in parts.get("sections", [])],
            "disagreements": m(parts.get("disagreements", []))}


def reserve(cfg: Settings) -> int:
    """Model calls kept back for the fact checker, writer, judge and editor."""
    return 2 + (1 if cfg.judge else 0) + cfg.editor_passes


# --------------------------------------------------------------------------- graph
def build_graph(deps: Deps, checkpointer=None):
    cfg = deps.cfg

    def plan_node(s: RunState) -> dict:
        if s.get("fixed_plan"):
            p = Plan.model_validate(s["fixed_plan"])
            return {"plan": p.model_dump(), "round": 1,
                    "log": [f"Planner: re-using the previous run's {len(p.subquestions)} sub-questions (weekly mode)."]}
        llm = deps.get_llm()
        enabled = tuple(k for k in cfg.sources if k in deps.get_connectors(s.get("demo", False)))
        lib = deps.library_titles() if "library" in enabled else []
        if "library" in enabled and not lib and not s.get("demo"):
            enabled = tuple(k for k in enabled if k != "library")
        p = planner.plan(s["question"], llm, enabled, cfg.max_subquestions, lib)
        lines = [f"Planner ({p.method}): {len(p.subquestions)} sub-questions."] + \
                [f"  {q.id}: {q.question}" for q in p.subquestions]
        return {"plan": p.model_dump(), "round": 1, "log": lines}

    def review_plan(s: RunState) -> dict:
        if not s.get("review"):
            return {}
        decision = interrupt({"kind": "plan", "plan": s["plan"]})
        if decision.get("action") == "cancel":
            return {"status_text": "cancelled", "log": ["You cancelled the run at the plan review."]}
        edited = decision.get("subquestions")
        if not edited:
            return {"log": ["Plan approved as written."]}
        p = plan_of(s)
        by_id = {q.id: q for q in p.subquestions}
        subqs = []
        for i, row in enumerate(edited):
            q = clean_question(row.get("question", ""), 300)
            if not q:
                continue
            old = by_id.get(row.get("id", ""))
            queries = [clean_question(x, 120) for x in row.get("queries") or (old.queries if old and old.question == q else [q])]
            subqs.append(SubQuestion(id=f"Q{len(subqs) + 1}", question=q, why=old.why if old else "",
                                     queries=[x for x in queries if x][:3] or [q],
                                     sources=row.get("sources") or (old.sources if old else list(cfg.sources))))
        if not subqs:
            return {"status_text": "cancelled", "log": ["The edited plan had no sub-questions; run cancelled."]}
        p = p.model_copy(update={"subquestions": subqs, "method": p.method + "+edited"})
        return {"plan": p.model_dump(), "log": [f"Plan edited by you: {len(subqs)} sub-questions."]}

    def fan_out(s: RunState):
        if s.get("status_text") == "cancelled":
            return END
        p = plan_of(s)
        return [Send("research", _payload(s, q, 1, q.queries)) for q in p.subquestions]

    def _payload(s: dict, q: SubQuestion, round_no: int, queries: list[str]) -> dict:
        return {"run_id": s["run_id"], "question": s["question"], "demo": s.get("demo", False),
                "subq": q.model_dump(), "round": round_no, "queries": queries,
                "sources": s.get("sources") or {},
                "claims": s.get("claims", []), "status": (s.get("status") or {}).get(q.id)}

    def research(p: dict) -> dict:
        q = SubQuestion.model_validate(p["subq"])
        tdir = deps.texts_dir(p["run_id"])
        tdir.mkdir(parents=True, exist_ok=True)
        known = {k: Source.model_validate(v) for k, v in (p.get("sources") or {}).items()}
        # follow-up rounds also read pages the other researchers fetched: cross-pollination, no re-fetching
        texts = {f.stem: f.read_text(encoding="utf-8") for f in tdir.glob("*.txt") if f.stem in known} \
            if p["round"] > 1 else {}
        existing = [Claim.model_validate(c) for c in p.get("claims", [])]
        res = researcher.research(q, p["question"], p["round"], p["queries"], deps.get_connectors(p.get("demo", False)),
                                  cfg, deps.get_llm(), known, texts, existing, deps.get_embedder())
        for sid, text in res.texts.items():
            (tdir / f"{sid}.txt").write_text(text, encoding="utf-8")
        prev = SubQStatus.model_validate(p["status"]) if p.get("status") else SubQStatus(subq_id=q.id)
        st = prev.model_copy(update={"rounds": p["round"], "new_last_round": len(res.claims),
                                     "gaps": res.gaps, "follow_up": res.follow_up,
                                     "answer": res.answer or prev.answer})
        return {"sources": {k: v.model_dump() for k, v in res.sources.items()},
                "passages": {k: v.model_dump() for k, v in res.passages.items()},
                "claims": [c.model_dump() for c in res.claims], "rejected": [r.model_dump() for r in res.rejected],
                "status": {q.id: st.model_dump()}, "log": res.log}

    def coverage_node(s: RunState) -> dict:
        p = plan_of(s)
        claims = claims_of(s, checked=False)
        sources = sources_of(s)
        status = {k: SubQStatus.model_validate(v) for k, v in (s.get("status") or {}).items()}
        round_no = s.get("round", 1)
        active = [q for q in p.subquestions if q.id in status and status[q.id].rounds == round_no and not status[q.id].done]
        left = deps.budget_left() if deps.get_llm() is not None else None
        out, lines, wanting = {}, [], 0
        for q in active:
            st = coverage.assess(q, status[q.id], claims, sources, cfg, left, reserve(cfg), wanting)
            if not st.done:
                wanting += 1
            out[q.id] = st.model_dump()
            lines.append(f"Coverage {q.id}: {st.reason}" + (f" -> searching: {'; '.join(st.follow_up)}" if not st.done else ""))
        return {"status": out, "round": round_no + 1, "log": lines}

    def next_round(s: RunState):
        p = plan_of(s)
        status = {k: SubQStatus.model_validate(v) for k, v in (s.get("status") or {}).items()}
        sends = [Send("research", _payload(s, q, s["round"], status[q.id].follow_up))
                 for q in p.subquestions if q.id in status and not status[q.id].done]
        return sends or "fact_check"

    def fact_check(s: RunState) -> dict:
        order = {q.id: i for i, q in enumerate(plan_of(s).subquestions)}
        claims = sorted(claims_of(s, checked=False), key=lambda c: (order.get(c.subq_id, 99), c.round,
                                                                    int(c.id.split("c")[-1])))
        sources = sources_of(s)
        if not claims:
            return {"checked": [], "conflicts": [], "log": ["Fact Checker: no verified claims to check."]}
        claims, dupes = critic.dedupe(claims)
        checked, conflicts, notes = critic.critique(claims, sources, deps.get_llm(), s["question"])
        counts = {k: sum(c.support == k for c in checked) for k in ("corroborated", "single", "contested", "weak")}
        return {"checked": [c.model_dump() for c in checked], "conflicts": [c.model_dump() for c in conflicts],
                "critic_notes": notes,
                "log": [f"Fact Checker: {len(checked)} claims - {counts['corroborated']} corroborated, "
                        f"{counts['single']} single-source, {counts['contested']} contested, {counts['weak']} weak; "
                        f"{len(conflicts)} conflict(s)" + (f"; {dupes} duplicate(s) merged" if dupes else "") + "."]}

    def write_node(s: RunState) -> dict:
        p = plan_of(s)
        claims = claims_of(s)
        status = {k: SubQStatus.model_validate(v) for k, v in (s.get("status") or {}).items()}
        conflicts = [Conflict.model_validate(c) for c in s.get("conflicts", [])]
        draft, method = writer.write(p, claims, sources_of(s), status, conflicts, deps.get_llm())
        by_id = {c.id: c for c in claims}
        summary, sections, disagreements, slides, charts = writer.to_parts(draft, p, by_id)
        parts = {"title": draft.title.strip() or p.title, "summary": [x.model_dump() for x in summary],
                 "sections": [x.model_dump() for x in sections], "disagreements": [x.model_dump() for x in disagreements],
                 "slides": [x.model_dump() for x in slides], "charts": [x.model_dump() for x in charts],
                 "charts_dropped": sum(1 for ch in draft.charts) - len(charts)}
        n = len(_sentences(parts))
        return {"parts": parts, "method": method, "edit_pass": 0, "judge": {}, "rejudge": [],
                "log": [f"Writer ({method}): {n} sentences in {len(sections)} sections, {len(charts)} chart(s), "
                        f"{len(slides)} slides."]}

    def check(s: RunState) -> dict:
        claims = {c.id: c for c in claims_of(s)}
        passages = passages_of(s)
        parts = s["parts"]
        labels = dict(s.get("judge") or {})
        llm = deps.get_llm()
        sents = _sentences(parts)
        todo = [x for x in sents if (not labels or x.id in set(s.get("rejudge") or [])) and x.cites]
        if cfg.judge and llm is not None and todo and s.get("method") == "model":
            left = deps.budget_left()
            need = 1 + (cfg.editor_passes - s.get("edit_pass", 0))
            if left is None or left >= min(need, 1):
                try:
                    labels.update(editor.judge(todo, claims, llm))
                except Exception as e:  # the judge is a second opinion: never lose the report over it
                    log.warning("judge failed: %s", e)
        titles = {k: v.label() for k, v in sources_of(s).items()}
        scored = _map_sentences(parts, lambda x: faithfulness.score_sentence(x, claims, passages, cfg.min_faithfulness,
                                                                            labels.get(x.id, ""), titles))
        sents = _sentences(scored)
        bad = [x for x in sents if x.verdict in ("unsupported", "uncited")]
        mean = sum(x.score for x in sents) / max(1, len(sents))
        return {"parts": scored, "judge": labels, "rejudge": [],
                "log": [f"Faithfulness check{' (code + judge)' if labels else ' (code)'}: {len(sents)} sentences, "
                        f"{sum(x.verdict == 'supported' for x in sents)} supported, "
                        f"{sum(x.verdict == 'partial' for x in sents)} partial, {len(bad)} unsupported; "
                        f"mean score {mean:.2f}."]}

    def after_check(s: RunState) -> str:
        bad = [x for x in _sentences(s["parts"]) if x.verdict in ("unsupported", "uncited")]
        llm = deps.get_llm()
        if bad and llm is not None and s.get("method") == "model" and s.get("edit_pass", 0) < cfg.editor_passes:
            left = deps.budget_left()
            if left is None or left >= 1:
                return "edit"
        return "finalize"

    def edit_node(s: RunState) -> dict:
        claims = {c.id: c for c in claims_of(s)}
        parts = s["parts"]
        bad = [x for x in _sentences(parts) if x.verdict in ("unsupported", "uncited")]
        nearby: dict[str, list[str]] = {}
        for sec in parts.get("sections", []):
            ids = [c.id for c in claims.values() if c.subq_id == sec.get("subq_id")]
            for para in sec["paragraphs"]:
                for x in para:
                    nearby[x["id"]] = ids
        for x in bad:
            nearby.setdefault(x.id, list(claims))
        try:
            edits = editor.edit(bad, claims, nearby, deps.get_llm())
        except Exception as e:
            log.warning("editor failed: %s", e)
            return {"edit_pass": s.get("edit_pass", 0) + 1, "log": [f"Editor: failed ({e}); unsupported sentences "
                                                                     "will be removed."]}
        removed = list(s.get("removed") or [])
        rewritten = []

        def apply(x: ReportSentence) -> ReportSentence | None:
            e = edits.get(x.id)
            if e is None:
                return x
            action, text, cites = e
            if action == "delete" or not text:
                removed.append({**x.model_dump(), "reasons": [*x.reasons, "deleted by the editor"]})
                return None
            rewritten.append(x.id)
            text, cites = writer.clean_sentence(text, cites)
            return x.model_copy(update={"text": text, "cites": cites or x.cites, "edited": True})

        new_parts = _map_sentences(parts, apply)
        n_del = sum(1 for e in edits.values() if e[0] == "delete" or not e[1])
        return {"parts": new_parts, "removed": removed, "rejudge": rewritten, "edit_pass": s.get("edit_pass", 0) + 1,
                "log": [f"Editor: {len(rewritten)} sentence(s) rewritten, {n_del} deleted, "
                        f"{len(bad) - len(edits)} left as they were."]}

    def finalize(s: RunState) -> dict:
        claims = {c.id: c for c in claims_of(s)}
        passages = passages_of(s)
        parts = s["parts"]
        removed = [ReportSentence.model_validate(x) for x in s.get("removed") or []]

        def keep(x: ReportSentence) -> ReportSentence | None:
            if x.verdict in ("unsupported", "uncited"):
                removed.append(x)
                return None
            return x

        def no_repeats(rows: list[dict]) -> list[dict]:
            """Within one block (summary, a section, disagreements), drop a sentence that repeats an earlier one,
            e.g. an editor rewrite that copies its neighbour. The summary may restate the body; that is its job."""
            out = []
            for x in rows:
                if any(jaccard(x["text"], y["text"]) >= 0.6 for y in out):
                    removed.append(ReportSentence.model_validate(x).model_copy(
                        update={"reasons": [*x.get("reasons", []), "repeats an earlier sentence"]}))
                else:
                    out.append(x)
            return out

        final = _map_sentences(parts, keep)
        final["summary"] = no_repeats(final.get("summary", []))
        final["disagreements"] = no_repeats(final.get("disagreements", []))
        for sec in final.get("sections", []):
            flat = no_repeats([x for p in sec["paragraphs"] for x in p])
            ids = {x["id"] for x in flat}
            sec["paragraphs"] = [[x for x in p if x["id"] in ids] for p in sec["paragraphs"]]
        sections = []
        for sec in final.get("sections", []):
            paras = [[ReportSentence.model_validate(x) for x in p] for p in sec["paragraphs"]]
            paras = [p for p in paras if p]
            if paras:
                sections.append(Section(heading=sec["heading"], subq_id=sec.get("subq_id", ""), paragraphs=paras))
        titles = {k: v.label() for k, v in sources_of(s).items()}
        slides = []
        for sl in parts.get("slides", []):
            bullets = [faithfulness.score_sentence(ReportSentence.model_validate(b), claims, passages, cfg.min_faithfulness,
                                                   titles=titles) for b in sl["bullets"]]
            bullets = [b for b in bullets if b.verdict in ("supported", "partial")]
            if bullets:
                slides.append(Slide(title=sl["title"], bullets=bullets))
        summary = [ReportSentence.model_validate(x) for x in final.get("summary", [])]
        disagreements = [ReportSentence.model_validate(x) for x in final.get("disagreements", [])]
        kept = summary + [x for sec in sections for p in sec.paragraphs for x in p] + disagreements
        faith = faithfulness.summarize(kept, len(removed), claims, passages, bool(s.get("judge")), titles)
        report = Report(run_id=s["run_id"], question=s["question"], title=parts.get("title") or plan_of(s).title,
                        created=datetime.now().isoformat(timespec="seconds"), summary=summary, sections=sections,
                        disagreements=disagreements, limitations=limitations(s, claims), slides=slides,
                        charts=[Chart.model_validate(c) for c in parts.get("charts", [])], removed=removed,
                        faithfulness=faith, method=s.get("method", "extractive"),
                        stats=run_stats(s, claims))
        deps.save(dict(s), report)
        return {"report": report.model_dump(), "status_text": "done",
                "log": [f"Report: {faith.sentences} sentences kept, {faith.removed} removed; "
                        f"faithfulness {faith.mean_score:.2f}, citation precision {faith.citation_precision:.0%}, "
                        f"{report.stats['sources_cited']} sources cited."]}

    g = StateGraph(RunState)
    g.add_node("plan", plan_node)
    g.add_node("review_plan", review_plan)
    g.add_node("research", research)
    g.add_node("coverage", coverage_node)
    g.add_node("fact_check", fact_check)
    g.add_node("write", write_node)
    g.add_node("check", check)
    g.add_node("edit", edit_node)
    g.add_node("finalize", finalize)
    g.add_edge(START, "plan")
    g.add_edge("plan", "review_plan")
    g.add_conditional_edges("review_plan", fan_out, ["research", END])
    g.add_edge("research", "coverage")
    g.add_conditional_edges("coverage", next_round, ["research", "fact_check"])
    g.add_edge("fact_check", "write")
    g.add_edge("write", "check")
    g.add_conditional_edges("check", after_check, ["edit", "finalize"])
    g.add_edge("edit", "check")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def limitations(s: dict, claims: dict[str, Claim]) -> list[str]:
    out = []
    p = plan_of(s)
    status = {k: SubQStatus.model_validate(v) for k, v in (s.get("status") or {}).items()}
    for q in p.subquestions:
        st = status.get(q.id)
        if st is None:
            continue
        if st.claims < 2 or st.domains < 2:
            out.append(f"{q.id} ({q.question}) rests on thin evidence: {st.claims} verified claim(s) from "
                       f"{st.domains} site(s).")
        if st.gaps:
            out.append(f"{q.id}: still open - {'; '.join(st.gaps[:2])}.")
    vals = list(claims.values())
    if vals:
        single = sum(c.support == "single" for c in vals)
        if single / len(vals) > 0.5:
            out.append(f"{single} of {len(vals)} claims come from a single source each; treat them as reported, "
                       "not established.")
    sources = sources_of(s)
    injected = [x for x in sources.values() if x.removed_lines]
    if injected:
        out.append(f"{len(injected)} source(s) contained instruction-like text aimed at AI systems "
                   f"({', '.join(x.domain for x in injected)}); those lines were removed and the source down-weighted.")
    abstracts = sum(x.kind in ("openalex", "scholar", "arxiv") for x in sources.values())
    if abstracts:
        out.append(f"Scholarly sources ({abstracts}) were read from their abstracts only, not the full papers.")
    out += [f"Fact checker: {n}" for n in s.get("critic_notes") or []]
    return out


def run_stats(s: dict, claims: dict[str, Claim]) -> dict:
    sources = sources_of(s)
    status = s.get("status") or {}
    parts = s.get("parts") or {}
    cited_claims = set()
    for x in _sentences(parts):
        cited_claims.update(x.cites)
    cited_sources = {claims[c].source_id for c in cited_claims if c in claims}
    return {"subquestions": len(plan_of(s).subquestions),
            "rounds": max([v.get("rounds", 0) for v in status.values()] or [0]),
            "sources_read": len(sources), "sources_cited": len(cited_sources),
            "domains": len({x.domain for x in sources.values()}),
            "claims": len(claims), "claims_rejected": len(s.get("rejected") or []),
            "conflicts": len(s.get("conflicts") or []),
            "charts_dropped": parts.get("charts_dropped", 0),
            "by_kind": {k: sum(x.kind == k for x in sources.values()) for k in sorted({x.kind for x in sources.values()})}}
