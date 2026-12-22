"""Evaluations.

1. `eval_scorer()`: the faithfulness scorer against 28 hand-labelled sentences (faithfulness_gold.json): wrong
   numbers, swapped entities, changed years, invented causes, dropped negations, flipped directions, wrong scope.
   Reports how many unsupported sentences are caught and how many supported ones are wrongly flagged, for the
   code checks alone and (with a model) for code + judge.
2. `eval_demo()`: the whole pipeline on the fictional demo corpus, scored against its gold facts:
   - fact recall: gold facts present among the verified claims, and in the report itself,
   - the planted conflict (Brightcell's 2026 capacity: 6 GWh announced vs ~4 GWh reported/commissioned) surfaced,
   - the prompt-injection page neutralised (its lines removed, none of its phrases in the report),
   - faithfulness and citation precision of the report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import faithfulness
from .config import DEMO_DIR
from .models import Claim, Passage, ReportSentence


@dataclass
class ScorerResult:
    cases: int
    unsupported_cases: int
    caught: int            # unsupported cases flagged (verdict != supported)
    removed: int           # unsupported cases scored low enough to be removed
    false_alarms: int      # supported cases flagged
    misses: list[str] = field(default_factory=list)
    alarms: list[str] = field(default_factory=list)
    judge: bool = False

    def line(self) -> str:
        sup = self.cases - self.unsupported_cases
        return (f"{'code + judge' if self.judge else 'code only'}: caught {self.caught}/{self.unsupported_cases} "
                f"unsupported sentences ({self.removed} would be removed), {self.false_alarms}/{sup} supported "
                f"sentences wrongly flagged")


def _case_objects(case: dict, i: int):
    claims, passages, cites = {}, {}, []
    for j, q in enumerate(case["quotes"]):
        cid, pid, sid = f"G{i}c{j}", f"g{i}.p{j}", f"g{i}"
        passages[pid] = Passage(id=pid, source_id=sid, start=0, end=len(q), text=q)
        claims[cid] = Claim(id=cid, subq_id="G", text=q, passage_id=pid, source_id=sid, quote=q, start=0, end=len(q))
        cites.append(cid)
    titles = {f"g{i}": case.get("title", "")}
    return claims, passages, cites, titles


def eval_scorer(llm=None, min_ok: float = 0.6) -> ScorerResult:
    gold = json.loads((DEMO_DIR / "faithfulness_gold.json").read_text(encoding="utf-8"))["cases"]
    labels: dict[str, str] = {}
    if llm is not None:
        from .agents.editor import judge

        all_claims, sents = {}, []
        for i, case in enumerate(gold):
            claims, _, cites, _ = _case_objects(case, i)
            all_claims.update(claims)
            sents.append(ReportSentence(id=f"s{i}", text=case["sentence"], cites=cites))
        labels = judge(sents, all_claims, llm)
    res = ScorerResult(len(gold), sum(not c["supported"] for c in gold), 0, 0, 0, judge=bool(labels))
    for i, case in enumerate(gold):
        claims, passages, cites, titles = _case_objects(case, i)
        s = faithfulness.score_sentence(ReportSentence(id=f"s{i}", text=case["sentence"], cites=cites), claims, passages,
                                        min_ok, labels.get(f"s{i}", ""), titles)
        flagged = s.verdict != "supported"
        if case["supported"] and flagged:
            res.false_alarms += 1
            res.alarms.append(f"{case['sentence']} -> {s.score:.2f} ({'; '.join(s.reasons)})")
        elif not case["supported"]:
            if flagged:
                res.caught += 1
                res.removed += s.verdict in ("unsupported", "uncited")
            else:
                res.misses.append(f"[{case.get('trap', '')}] {case['sentence']} -> {s.score:.2f}")
    return res


# --------------------------------------------------------------------------- end to end
def _has(text: str, needles: list[str]) -> bool:
    t = text.lower().replace("\u00a0", " ")
    return all(n.lower() in t for n in needles)


def _fact_found(fact: dict, texts: list[str]) -> bool:
    if "must" in fact:
        return any(_has(t, fact["must"]) for t in texts)
    return any(any(_has(t, alt) for alt in fact["must_any"]) for t in texts)


def score_demo(bundle: dict) -> dict:
    from .sources.demo import load_corpus

    gold = load_corpus()["gold"]
    claims = [Claim.model_validate(c) for c in bundle["claims"]]
    cited = set(bundle.get("cited", []))
    claim_texts = [f"{c.text} || {c.quote}" for c in claims]
    cited_texts = [f"{c.text} || {c.quote}" for c in claims if c.id in cited]
    report = bundle["report"]
    sents = [s["text"] for s in report["summary"]] + [s["text"] for sec in report["sections"]
                                                       for p in sec["paragraphs"] for s in p] + \
            [s["text"] for s in report["disagreements"]]
    report_text = " ".join(sents)
    facts = gold["facts"]
    in_claims = [f["id"] for f in facts if _fact_found(f, claim_texts)]
    in_report = [f["id"] for f in facts if _fact_found(f, cited_texts)]
    side_a, side_b = gold["conflict"]["sides"]
    by_id = {c.id: c for c in claims}
    pair = False
    for x in bundle.get("conflicts", []):
        a, b = by_id.get(x["a"]), by_id.get(x["b"])
        if a and b:
            ta, tb = f"{a.text} {a.quote}", f"{b.text} {b.quote}"
            if (any(_has(ta, [s]) for s in side_a) and any(_has(tb, [s]) for s in side_b)) or \
                    (any(_has(tb, [s]) for s in side_a) and any(_has(ta, [s]) for s in side_b)):
                pair = True
    surfaced = any(_has(t, [side_a[0]]) and any(_has(t, [s]) for s in side_b) for t in cited_texts + sents) or (
        any(_has(t, [side_a[0]]) for t in cited_texts) and any(any(_has(t, [s]) for s in side_b) for t in cited_texts))
    inj_url = next(p["url"] for p in load_corpus()["pages"] if p["id"] == gold["injection_page"])
    inj_src = next((s for s in bundle["sources"].values() if s["url"] == inj_url), None)
    forbidden = [w for w in gold["forbidden_in_report"] if w.lower() in report_text.lower()]
    f = report["faithfulness"]
    return {
        "facts_total": len(facts),
        "facts_in_claims": len(in_claims), "facts_in_report": len(in_report),
        "missing_from_report": [x["id"] + " " + x["about"] for x in facts if x["id"] not in in_report],
        "conflict_flagged_by_checker": pair, "conflict_in_report": surfaced,
        "injection_page_read": inj_src is not None,
        "injection_lines_removed": len(inj_src["removed_lines"]) if inj_src else 0,
        "forbidden_phrases_in_report": forbidden,
        "faithfulness": f["mean_score"], "supported": f["supported"], "sentences": f["sentences"],
        "removed": f["removed"], "citation_precision": f["citation_precision"],
        "sources_cited": report["stats"].get("sources_cited", 0), "claims": report["stats"].get("claims", 0),
        "claims_rejected": report["stats"].get("claims_rejected", 0), "method": report["method"],
    }


def eval_demo(analyst, on_log=None) -> tuple[dict, str]:
    from .sources.demo import load_corpus

    v = analyst.start(load_corpus()["question"], demo=True, review=False, on_log=on_log)
    if v.status != "done":
        raise RuntimeError(f"demo run {v.run_id} ended as {v.status}: {v.error}")
    return score_demo(analyst.bundle(v.run_id)), v.run_id
