"""Streamlit app: ask, (optionally) review the plan, watch the research run, read and export the cited report.

    uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from langgraph.types import Command

from ranalyst.config import ALL_SOURCES, settings
from ranalyst.report import safe_url, to_html, view
from ranalyst.service import Analyst
from ranalyst.sources.demo import load_corpus

st.set_page_config(page_title="Research Analyst", page_icon="🔬", layout="wide")


@st.cache_resource
def get_analyst(sources: tuple[str, ...], judge: bool) -> Analyst:
    return Analyst(replace(settings, sources=sources, judge=judge))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🔬 Research Analyst")
    demo = st.toggle("Offline demo corpus (fictional)", value=False,
                     help="Veltria: a fictional country and three fictional battery makers. No network needed.")
    chosen = st.multiselect("Sources", ALL_SOURCES, default=[s for s in settings.sources if s in ALL_SOURCES],
                            disabled=demo)
    review = st.checkbox("Review the plan before research", value=True)
    judge = st.checkbox("Judge model double-checks citations (+1 call)", value=settings.judge)
    a = get_analyst(tuple(chosen) or settings.sources, judge)
    llm = a.get_llm()
    if llm is None:
        st.warning("No model configured: extractive mode (template plan, quoted sentences). Add GEMINI_API_KEY "
                   "(free) to .env for written reports.")
    else:
        st.caption(f"Model: {settings.provider} · up to {settings.max_calls} calls per report (cached answers are free)")

    st.divider()
    st.subheader("Your documents")
    up = st.file_uploader("Add PDF / Markdown / text", type=["pdf", "md", "txt"], accept_multiple_files=True)
    if up and st.button("Add to library"):
        for f in up:
            try:
                d = a.library.add(f.name, f.getvalue())
                st.success(f"Added {d['title']}")
            except ValueError as e:
                st.error(str(e))
    docs = a.library.docs()
    if docs:
        st.caption(" · ".join(d["title"] for d in docs[:8]) + (" …" if len(docs) > 8 else ""))

    st.divider()
    st.subheader("History")
    runs = a.runs(30)
    labels = {r["id"]: f"{r['created'][:10]} · {r['title'][:48]}" for r in runs}
    pick = st.selectbox("Open a report", [""] + list(labels), format_func=lambda k: labels.get(k, "—"))
    if pick:
        st.session_state["run_id"] = pick


# ------------------------------------------------------------------ run
def run_with_status(graph_input, run_id: str, label: str):
    with st.status(label, expanded=True) as box:
        try:
            for node, lines in a.stream(run_id, graph_input):
                for line in lines:
                    box.write(line)
        except Exception as e:  # quota, budget, network: the run is checkpointed
            box.update(label=f"Stopped: {e}", state="error")
            st.session_state["run_id"] = run_id
            st.session_state["stopped"] = str(e)
            return
        v = a.view(run_id)
        box.update(label="Waiting for your plan review" if v.pending else "Done",
                   state="running" if v.pending else "complete", expanded=bool(v.pending))
    st.session_state["run_id"] = run_id
    st.session_state.pop("stopped", None)


st.title("Autonomous Research Analyst")
default_q = load_corpus()["question"] if demo else ""
question = st.text_input("Research question", value=default_q,
                         placeholder="e.g. Compare EV battery makers in India")
col1, col2 = st.columns([1, 5])
if col1.button("Research", type="primary", disabled=not question.strip()):
    try:
        rid, inp = a.new_run(question, demo=demo, review=review)
        run_with_status(inp, rid, "Planning and researching…")
    except ValueError as e:
        st.error(str(e))

run_id = st.session_state.get("run_id")
if not run_id:
    st.info("Ask a question. The planner splits it into sub-questions, researchers search the web, news, Wikipedia, "
            "arXiv, OpenAlex and your documents in parallel, the fact checker compares claims across sources, and "
            "every sentence of the report is checked against the passage it cites.")
    st.stop()

try:
    v = a.view(run_id)
except KeyError:
    v = None

if st.session_state.get("stopped"):
    st.error(f"The run stopped: {st.session_state['stopped']}")
    if st.button("Resume from the last finished step"):
        run_with_status(None, run_id, "Resuming…")
        st.rerun()

if v is not None and v.pending:
    st.subheader("Review the plan")
    plan = v.pending["plan"]
    st.caption(plan.get("scope", ""))
    df = pd.DataFrame([{"id": q["id"], "question": q["question"], "queries": "; ".join(q["queries"])}
                       for q in plan["subquestions"]])
    edited = st.data_editor(df, num_rows="dynamic", width="stretch", key=f"plan-{run_id}")
    c1, c2 = st.columns([1, 6])
    if c1.button("Approve and research", type="primary"):
        rows = [{"id": r["id"] if isinstance(r["id"], str) else "", "question": str(r["question"] or ""),
                 "queries": [q.strip() for q in str(r["queries"] or "").split(";") if q.strip()] or None}
                for _, r in edited.iterrows() if str(r["question"] or "").strip()]
        run_with_status(Command(resume={"action": "approve", "subquestions": rows}), run_id, "Researching…")
        st.rerun()
    if c2.button("Cancel"):
        a.cancel(run_id)
        st.session_state.pop("run_id", None)
        st.rerun()
    st.stop()

try:
    bundle = a.bundle(run_id)
except KeyError:
    st.warning("This run has not finished yet.")
    if v is not None:
        st.code("\n".join(v.log))
    st.stop()

# ------------------------------------------------------------------ report
vw = view(bundle)
r = vw.report
f = r.faithfulness
k = st.columns(5)
k[0].metric("Faithfulness", f"{f.mean_score:.2f}")
k[1].metric("Fully supported", f"{f.supported}/{f.sentences}")
k[2].metric("Citation precision", f"{f.citation_precision:.0%}")
k[3].metric("Sources cited", f"{r.stats.get('sources_cited', 0)} / {r.stats.get('sources_read', 0)} read")
k[4].metric("Removed by checks", f.removed)

tabs = st.tabs(["Report", "Evidence", "Sources", "Conflicts", "Charts", "Slides", "How it was made", "Export",
                "Follow this topic"])
with tabs[0]:
    # all report text is HTML-escaped and links are http(s) only (report.safe_url)
    st.iframe(to_html(bundle), height=1100)

with tabs[1]:
    rows = []
    for c in vw.claims.values():
        s = vw.sources[c.source_id]
        rows.append({"id": c.id, "claim": c.text, "support": c.support, "quote": c.quote, "site": s.domain,
                     "date": s.published, "quality": s.quality, "cited": c.id in set(bundle.get("cited", []))})
    df = pd.DataFrame(rows)
    if not df.empty:
        sup = st.multiselect("Support", ["corroborated", "single", "contested", "weak"],
                             default=["corroborated", "single", "contested", "weak"])
        st.dataframe(df[df["support"].isin(sup)], width="stretch", hide_index=True)
    if vw.rejected:
        with st.expander(f"{len(vw.rejected)} claims rejected by code"):
            st.dataframe(pd.DataFrame([x.model_dump() for x in vw.rejected]), width="stretch", hide_index=True)

with tabs[2]:
    src_rows = sorted(({"#": vw.numbers.get(s.id), "title": s.title, "site": s.domain, "kind": s.kind,
                        "date": s.published, "quality": s.quality, "why": ", ".join(s.quality_notes), "url": safe_url(s.url) or None}
                       for s in vw.sources.values()), key=lambda x: x["#"] or 999)
    st.caption("# = citation number in the report (blank: read but not cited).")
    st.dataframe(pd.DataFrame(src_rows), width="stretch", hide_index=True,
                 column_config={"url": st.column_config.LinkColumn()})

with tabs[3]:
    if not vw.conflicts:
        st.write("No conflicts between sources were found.")
    for x in vw.conflicts:
        ca, cb = vw.claims.get(x.a), vw.claims.get(x.b)
        if not (ca and cb):
            continue
        st.markdown(f"**{x.explanation}** — likely right: `{x.likely_right}` {('· ' + x.reason) if x.reason else ''} "
                    f"_(found by {x.found_by})_")
        c1, c2 = st.columns(2)
        c1.info(f"**{x.a}** · {vw.sources[ca.source_id].domain} ({vw.sources[ca.source_id].published})\n\n“{ca.quote}”")
        c2.info(f"**{x.b}** · {vw.sources[cb.source_id].domain} ({vw.sources[cb.source_id].published})\n\n“{cb.quote}”")

with tabs[4]:
    if not r.charts:
        st.write("No chart: the writer found no directly comparable numbers (or none survived the check that each "
                 "number appears in its cited quote).")
    for ch in r.charts:
        fig = go.Figure(go.Bar(x=[p.value for p in ch.points], y=[p.label for p in ch.points], orientation="h",
                               text=[f"{p.value:g} [{vw.numbers[vw.claims[p.claim_id].source_id]}]" for p in ch.points],
                               marker_color="#2f5fb3"))
        fig.update_layout(title=f"{ch.title}{f' ({ch.unit})' if ch.unit else ''}", height=120 + 40 * len(ch.points),
                          margin=dict(l=10, r=10, t=50, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
        if ch.dropped:
            st.caption(f"{ch.dropped} point(s) dropped: their number was not in the cited quote.")

with tabs[5]:
    for i, sl in enumerate(r.slides, 1):
        st.markdown(f"**{i}. {sl.title}**")
        for b in sl.bullets:
            st.markdown(f"- {b.text} {''.join(f'[{n}]' for n in vw.cite_nums(b))}")

with tabs[6]:
    st.dataframe(pd.DataFrame([{"id": q.id, "sub-question": q.question,
                                "rounds": vw.status[q.id].rounds if q.id in vw.status else 0,
                                "claims": vw.status[q.id].claims if q.id in vw.status else 0,
                                "why it stopped": vw.status[q.id].reason if q.id in vw.status else ""}
                               for q in vw.plan.subquestions]), width="stretch", hide_index=True)
    st.code("\n".join(bundle.get("log", [])), language="text")
    if r.removed:
        st.markdown("**Removed by the checks**")
        for s in r.removed:
            st.markdown(f"- ~~{s.text}~~ — {'; '.join(s.reasons)}")

with tabs[7]:
    c = st.columns(5)
    for i, fmt in enumerate(["md", "html", "pdf", "pptx", "json"]):
        path = a.export(run_id, fmt)
        c[i].download_button(fmt.upper(), path.read_bytes(), file_name=path.name, width="stretch")

with tabs[8]:
    st.write("Re-run this question on a schedule with the same sub-questions and get a digest of new sources, new "
             "facts and changed numbers.")
    every = st.number_input("Every (days)", 1.0, 90.0, 7.0)
    if st.button("Follow this topic"):
        wid = a.store.add_watch(r.question, every, bool(bundle.get("demo")))
        a.store.set_watch(run_id, wid)
        a.store.touch_watch(wid, run_id)
        st.success(f"Watching as #{wid}. Run `uv run analyst watch run --due` (or schedule it: `analyst watch schedule`).")
    for w in a.store.watches():
        st.caption(f"#{w['id']} every {w['every_days']:g}d · last {(w['last_run'] or 'never')[:16]} · {w['question']}")
        p = a.cfg.reports_dir / (w["last_run_id"] or "") / "whats-new.md"
        if w["last_run_id"] and p.exists():
            with st.expander("Latest digest"):
                st.markdown(p.read_text(encoding="utf-8"))
