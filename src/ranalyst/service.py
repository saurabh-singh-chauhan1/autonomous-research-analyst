"""The one object the CLI, the Streamlit app and the weekly mode use."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import Settings, settings as default_settings
from .graph import Deps, build_graph
from .index import Embedder
from .llm import BudgetLLM, LLM, LLMError, make_llm
from .models import Plan, Report
from .report import to_html, to_markdown
from .sanitize import clean_question
from .sources import make_connectors
from .sources.library import LibrarySource
from .store import Store


@dataclass
class RunView:
    run_id: str
    values: dict
    pending: dict | None
    next: tuple
    error: str = ""

    @property
    def status(self) -> str:
        if self.error:
            return "failed"
        if self.pending:
            return "waiting_review"
        if self.values.get("status_text") == "cancelled":
            return "cancelled"
        return "done" if self.values.get("report") else ("stopped" if self.next else "done")

    @property
    def log(self) -> list[str]:
        return list(self.values.get("log") or [])

    @property
    def report(self) -> Report | None:
        r = self.values.get("report")
        return Report.model_validate(r) if r else None


class Analyst:
    def __init__(self, cfg: Settings | None = None, llm: LLM | None | str = "auto", connectors: dict | None = None):
        self.cfg = cfg or default_settings
        self.cfg.ensure_dirs()
        self._llm = llm
        self._connectors: dict[bool, dict] = {}
        self._injected: set = set()
        if connectors is not None:  # tests inject fakes
            self._connectors[False] = connectors
            self._injected.add(False)
        self._embedder = None
        self.store = Store(self.cfg.db_path)
        self.library = LibrarySource(self.cfg)
        self._watch_id: int | None = None
        self.page_max_age: float | None = None  # set by the weekly mode: re-fetch pages older than this
        self.checkpointer = SqliteSaver(sqlite3.connect(self.cfg.checkpoint_path, check_same_thread=False))
        deps = Deps(cfg=self.cfg, get_llm=self.get_llm, get_connectors=self.connectors, get_embedder=self.embedder,
                    budget_left=self.budget_left, texts_dir=lambda rid: self.cfg.data_dir / "runs" / rid / "texts",
                    library_titles=lambda: [d["title"] for d in self.library.docs()], save=self._save)
        self.graph = build_graph(deps, self.checkpointer)

    # ------------------------------------------------------------------ dependencies
    def get_llm(self) -> LLM | None:
        if self._llm == "auto":
            self._llm = make_llm(self.cfg, max_calls=self.cfg.max_calls)
        return self._llm  # type: ignore[return-value]

    def _budget(self) -> BudgetLLM | None:
        inner = self.get_llm()
        while inner is not None:
            if isinstance(inner, BudgetLLM):
                return inner
            inner = getattr(inner, "inner", None)
        return None

    def budget_left(self) -> int | None:
        b = self._budget()
        return None if b is None or not b.limit else b.limit - b.used

    def calls_used(self) -> int:
        b = self._budget()
        return b.used if b else 0

    def connectors(self, demo: bool = False) -> dict:
        if self.page_max_age is not None and not demo and False not in getattr(self, "_injected", set()):
            key = ("fresh", self.page_max_age)
            if key not in self._connectors:
                self._connectors[key] = make_connectors(self.cfg, max_age_days=self.page_max_age)
            return self._connectors[key]
        if demo not in self._connectors:
            self._connectors[demo] = make_connectors(self.cfg, demo=demo)
        return self._connectors[demo]

    def embedder(self):
        if self.cfg.retrieval != "hybrid":
            return None
        if self._embedder is None:
            self._embedder = Embedder(self.cfg)
        return self._embedder

    # ------------------------------------------------------------------ runs
    @staticmethod
    def _config(run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}}

    def view(self, run_id: str, error: str = "") -> RunView:
        snap = self.graph.get_state(self._config(run_id))
        if not snap.values:
            raise KeyError(f"No run '{run_id}'")
        interrupts = list(getattr(snap, "interrupts", ()) or [])
        if not interrupts:
            for task in snap.tasks or ():
                interrupts += list(task.interrupts or ())
        return RunView(run_id, dict(snap.values), interrupts[0].value if interrupts else None,
                       tuple(snap.next or ()), error)

    def new_run(self, question: str, demo: bool = False, review: bool | None = None,
                plan: Plan | None = None) -> tuple[str, dict]:
        q = clean_question(question)
        if len(q) < 8:
            raise ValueError("Ask a full question (at least a few words).")
        run_id = f"{date.today():%Y%m%d}-{uuid.uuid4().hex[:6]}"
        inp = {"run_id": run_id, "question": q, "demo": demo,
               "review": self.cfg.review_plan if review is None else review, "log": []}
        if plan is not None:
            inp["fixed_plan"] = plan.model_dump()
        return run_id, inp

    def stream(self, run_id: str, graph_input: Any) -> Iterator[tuple[str, list[str]]]:
        b = self._budget()
        if b is not None:
            b.used = 0  # every run (and every resume) gets its own budget
        for chunk in self.graph.stream(graph_input, self._config(run_id), stream_mode="updates"):
            for node, update in chunk.items():
                yield node, list(update.get("log") or []) if isinstance(update, dict) else []

    def run(self, run_id: str, graph_input: Any, on_log=None) -> RunView:
        try:
            for node, lines in self.stream(run_id, graph_input):
                if on_log:
                    for line in lines:
                        on_log(node, line)
        except (LLMError, ValueError) as e:
            return self.view(run_id, error=str(e))
        return self.view(run_id)

    def start(self, question: str, demo: bool = False, review: bool | None = None, on_log=None,
              plan: Plan | None = None) -> RunView:
        run_id, inp = self.new_run(question, demo, review, plan)
        return self.run(run_id, inp, on_log)

    def approve_plan(self, run_id: str, subquestions: list[dict] | None = None, on_log=None) -> RunView:
        if not self.view(run_id).pending:
            raise ValueError(f"Run {run_id} is not waiting for plan review.")
        return self.run(run_id, Command(resume={"action": "approve", "subquestions": subquestions}), on_log)

    def cancel(self, run_id: str) -> RunView:
        return self.run(run_id, Command(resume={"action": "cancel"}))

    def resume(self, run_id: str, on_log=None) -> RunView:
        """Continues a run that stopped on an error (quota, budget, network) from its last finished step."""
        v = self.view(run_id)
        if v.pending or not v.next:
            return v
        return self.run(run_id, None, on_log)

    def _save(self, state: dict, report: Report) -> None:
        cited = {c for s in report.all_sentences() + [b for sl in report.slides for b in sl.bullets] for c in s.cites}
        claims = state.get("checked") or state.get("claims") or []
        passages = {k: v for k, v in (state.get("passages") or {}).items()
                    if any(c["passage_id"] == k for c in claims)}
        bundle = {"report": report.model_dump(), "plan": state["plan"], "claims": claims,
                  "sources": state.get("sources") or {}, "passages": passages,
                  "conflicts": state.get("conflicts") or [], "rejected": state.get("rejected") or [],
                  "status": state.get("status") or {}, "log": state.get("log") or [], "cited": sorted(cited),
                  "demo": bool(state.get("demo"))}
        self.store.save_run(bundle, self._watch_id)
        out = self.cfg.reports_dir / report.run_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(to_markdown(bundle), encoding="utf-8")
        (out / "report.html").write_text(to_html(bundle), encoding="utf-8")

    # ------------------------------------------------------------------ finished reports
    def bundle(self, run_id: str) -> dict:
        b = self.store.bundle(run_id)
        if b is None:
            raise KeyError(f"No finished report '{run_id}'")
        return b

    def report_path(self, run_id: str, kind: str = "html") -> Path:
        return self.cfg.reports_dir / run_id / f"report.{kind}"

    def export(self, run_id: str, fmt: str) -> Path:
        from . import export

        b = self.bundle(run_id)
        out = self.cfg.reports_dir / run_id
        out.mkdir(parents=True, exist_ok=True)
        if fmt == "md":
            path = out / "report.md"
            path.write_text(to_markdown(b), encoding="utf-8")
        elif fmt == "html":
            path = out / "report.html"
            path.write_text(to_html(b), encoding="utf-8")
        elif fmt == "pdf":
            path = export.to_pdf(b, out / "report.pdf")
        elif fmt == "pptx":
            path = export.to_pptx(b, out / "slides.pptx")
        elif fmt == "json":
            import json

            path = out / "bundle.json"
            path.write_text(json.dumps(b, indent=1, ensure_ascii=False), encoding="utf-8")
        else:
            raise ValueError(f"Unknown format '{fmt}' (md, html, pdf, pptx, json).")
        return path

    def runs(self, limit: int = 50) -> list[dict]:
        return self.store.runs(limit)

    # ------------------------------------------------------------------ library
    def ingest(self, path: str | Path, title: str = "", published: str = "") -> dict:
        p = Path(path)
        return self.library.add(p.name, p.read_bytes(), title, published)

    def close(self) -> None:
        self.store.close()
