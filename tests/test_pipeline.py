"""Whole runs through the LangGraph workflow, on the offline demo corpus."""

from datetime import datetime, timedelta

from conftest import FakeLLM

from ranalyst.evals import eval_demo
from ranalyst.report import fragment_url, to_html, to_markdown
from ranalyst.service import Analyst
from ranalyst.sources.demo import load_corpus
from ranalyst.watch import diff, due, run_watch, schedule_commands

Q = load_corpus()["question"]


def test_extractive_run_end_to_end(cfg):
    a = Analyst(cfg, llm=None)
    metrics, run_id = eval_demo(a)
    assert metrics["method"] == "extractive"
    assert metrics["faithfulness"] >= 0.95 and metrics["removed"] == 0
    assert metrics["facts_in_report"] >= 8
    assert metrics["forbidden_phrases_in_report"] == []
    b = a.bundle(run_id)
    md, html = to_markdown(b), to_html(b)
    assert "## Sources" in md and "(#src-1)" in md and 'id="src-1"' in html
    assert a.report_path(run_id, "html").exists()
    for fmt in ("pdf", "pptx", "json"):
        assert a.export(run_id, fmt).stat().st_size > 1000
    # every cited claim's quote is the exact text of its source at its offsets
    texts = cfg.data_dir / "runs" / run_id / "texts"
    for c in b["claims"]:
        src_text = (texts / f"{c['source_id']}.txt").read_text(encoding="utf-8")
        assert src_text[c["start"]:c["end"]] == c["quote"]


def test_model_path_with_checks_reflection_and_editor(cfg):
    llm = FakeLLM()
    a = Analyst(cfg, llm=llm)
    v = a.start(Q, demo=True, review=False)
    assert v.status == "done", v.error
    vals = v.values
    plan = vals["plan"]
    assert [q["id"] for q in plan["subquestions"]] == ["Q1", "Q2", "Q3"]       # duplicate dropped
    assert "bogus" not in plan["subquestions"][0]["sources"]
    reasons = {r["reason"].split(":")[0] for r in vals["rejected"]}
    assert "quote not found in any retrieved passage" in reasons and "number(s) not in the quote" in reasons
    assert vals["status"]["Q1"]["rounds"] == 2                                  # gaps -> a follow-up round
    assert vals["status"]["Q2"]["rounds"] == 1
    assert all(c["b"] != "Q9c9" and c["a"] != c["b"] for c in vals["conflicts"])  # invalid conflicts dropped
    r = v.report
    texts = [s.text for s in r.all_sentences()]
    assert not any("987" in t for t in texts)                                   # the bad sentence was fixed
    # the editor rewrote it into a copy of its neighbour, so the repeat filter removed it
    assert any(x.edited and "repeats an earlier sentence" in x.reasons for x in r.removed)
    assert any(x.text == "Nothing cites this." for x in r.removed)
    assert r.charts and all(p.value != 12345 for ch in r.charts for p in ch.points) and r.stats["charts_dropped"] == 0
    assert r.charts[0].dropped == 1
    assert r.faithfulness.judge and r.faithfulness.unsupported == 0
    assert llm.calls.count("JudgeOut") == 2 and llm.calls.count("EditOut") == 1
    assert llm.calls[0] == "PlanOut" and llm.calls.count("DraftOut") == 1


def test_quota_stop_then_resume_without_repeating_research(cfg):
    broken = FakeLLM(fail_on="DraftOut")
    a = Analyst(cfg, llm=broken)
    v = a.start(Q, demo=True, review=False)
    assert v.status == "failed" and "quota" in v.error.lower()
    research_calls = broken.calls.count("FindingOut")
    fixed = FakeLLM()
    a._llm = fixed
    v2 = a.resume(v.run_id)
    assert v2.status == "done"
    assert fixed.calls.count("FindingOut") == 0 and fixed.calls.count("PlanOut") == 0 and research_calls >= 3


def test_plan_review_edit_and_cancel(cfg):
    a = Analyst(cfg, llm=None)
    v = a.start(Q, demo=True, review=True)
    assert v.status == "waiting_review" and v.pending["kind"] == "plan"
    rows = [{"id": "Q1", "question": "What capacity and tender awards does Halden Cells have?"},
            {"question": "What happened to Brightcell's second Morrow line?"}]
    v = a.approve_plan(v.run_id, rows)
    assert v.status == "done"
    assert [q["question"] for q in v.values["plan"]["subquestions"]] == [r["question"] for r in rows]
    v2 = a.start(Q, demo=True, review=True)
    assert a.cancel(v2.run_id).status == "cancelled"


def _bundle(run_id, created, claims, sources, cited):
    return {"report": {"run_id": run_id, "question": "q", "created": created}, "claims": claims, "sources": sources,
            "cited": cited}


def test_watch_diff_new_changed_gone():
    src = {"a": {"id": "a", "url": "https://a.example", "title": "A", "kind": "web", "domain": "a.example"},
           "b": {"id": "b", "url": "https://b.example", "title": "B", "kind": "news", "domain": "b.example"}}

    def c(i, sid, text):
        return {"id": i, "subq_id": "Q1", "text": text, "passage_id": sid + ".p1", "source_id": sid, "quote": text,
                "start": 0, "end": len(text)}

    old = _bundle("r1", "2026-12-01T08:00:00", [
        c("Q1c1", "a", "Brightcell's Morrow capacity is expected to be about 4 GWh in 2026."),
        c("Q1c2", "a", "Halden won 1.2 GWh in the first tender round."),
        c("Q1c3", "a", "Orrin plans a pilot line in the northern province.")], {"a": src["a"]}, ["Q1c1", "Q1c3"])
    new = _bundle("r2", "2026-12-08T08:00:00", [
        c("Q1c1", "a", "Brightcell's Morrow capacity is expected to be about 4.6 GWh in 2026."),
        c("Q1c2", "a", "Halden won 1.2 GWh in the first tender round."),
        c("Q1c3", "b", "VeltGrid opened a second tender round for 3 GWh of storage.")], src, ["Q1c1"])
    d = diff(old, new)
    kinds = {(x.kind, x.text[:20]) for x in d.changes}
    assert ("changed", "Brightcell's Morrow ") in kinds
    assert ("new", "VeltGrid opened a se") in kinds
    assert ("gone", "Orrin plans a pilot ") in kinds
    assert [s.url for s in d.new_sources] == ["https://b.example"]
    assert "Changed facts" in d.markdown() and "**Before:**" in d.markdown()


def test_watch_due_and_rerun_on_demo(cfg):
    now = datetime(2026, 12, 22, 9)
    ws = [{"id": 1, "last_run": None, "every_days": 7},
          {"id": 2, "last_run": (now - timedelta(days=8)).isoformat(), "every_days": 7},
          {"id": 3, "last_run": (now - timedelta(days=2)).isoformat(), "every_days": 7}]
    assert [w["id"] for w in due(ws, now)] == [1, 2]
    a = Analyst(cfg, llm=None)
    wid = a.store.add_watch(Q, 7, demo=True)
    v1, d1 = run_watch(a, a.store.watch(wid))
    assert v1.status == "done" and d1 is None
    v2, d2 = run_watch(a, a.store.watch(wid))
    assert v2.status == "done" and d2 is not None and d2.empty      # same corpus: nothing new
    assert "Planner: re-using" in "\n".join(v2.log)
    assert len(a.store.watch_runs(wid)) == 2
    assert "schtasks" in schedule_commands(cfg.data_dir)["windows"]


def test_fragment_links_point_at_the_quote():
    from ranalyst.models import Source

    s = Source(id="x", url="https://ex.example/page", title="t", kind="web")
    url = fragment_url(s, "Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh.")
    assert url.startswith("https://ex.example/page#:~:text=Halden%20Cells%20won%20the%20largest,")
    assert fragment_url(Source(id="y", url="library://a/b.pdf", title="t", kind="library"), "q") == ""
    assert fragment_url(Source(id="z", url="javascript:alert(1)", title="t", kind="openalex"), "some quote here") == ""
