"""Command line: `analyst research "question"`, `analyst watch ...`, `analyst eval`, `analyst export ...`."""

from __future__ import annotations

import json
import logging
import sys
import webbrowser
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
watch_app = typer.Typer(no_args_is_help=True, help="Follow a topic: re-run it on a schedule and report what changed.")
lib_app = typer.Typer(no_args_is_help=True, help="Your own documents (PDF, Markdown, text), searched like any source.")
app.add_typer(watch_app, name="watch")
app.add_typer(lib_app, name="library")


def _analyst(no_llm: bool = False, sources: str = ""):
    from dataclasses import replace

    from .config import settings
    from .service import Analyst

    cfg = settings
    if sources:
        cfg = replace(cfg, sources=tuple(s.strip().lower() for s in sources.split(",") if s.strip()))
    return Analyst(cfg, llm=None if no_llm else "auto")


def _say(node: str, line: str) -> None:
    style = {"plan": typer.colors.CYAN, "research": typer.colors.BLUE, "coverage": typer.colors.MAGENTA,
             "fact_check": typer.colors.YELLOW, "finalize": typer.colors.GREEN}.get(node)
    typer.secho(line, fg=style)


def _finish(a, v, open_report: bool) -> None:
    if v.status == "failed":
        typer.secho(f"\nStopped: {v.error}", fg=typer.colors.RED)
        typer.echo(f"Finished steps are saved. Continue with: analyst resume {v.run_id}")
        raise typer.Exit(1)
    if v.status == "cancelled":
        typer.echo("Cancelled.")
        return
    r = v.report
    if r is None:
        typer.echo(f"Run {v.run_id}: {v.status}")
        return
    f = r.faithfulness
    typer.secho(f"\n{r.title}", bold=True)
    for s in r.summary:
        typer.echo(f"  - {s.text}")
    typer.echo(f"\nfaithfulness {f.mean_score:.2f} · {f.supported}/{f.sentences} sentences fully supported · "
               f"{f.removed} removed · citation precision {f.citation_precision:.0%} · "
               f"{r.stats['sources_cited']} sources cited · model calls this run: {a.calls_used()}")
    html = a.report_path(v.run_id, "html")
    typer.echo(f"Report: {html}\n        {a.report_path(v.run_id, 'md')}")
    typer.echo(f"Export: analyst export {v.run_id} --format pdf|pptx")
    if open_report:
        webbrowser.open(html.resolve().as_uri())


def _review_loop(a, v):
    """Plan review in the terminal: approve, edit sub-questions, or cancel."""
    while v.status == "waiting_review":
        plan = v.pending["plan"]
        typer.secho(f"\nPlan: {plan['title']}", bold=True)
        for q in plan["subquestions"]:
            typer.echo(f"  {q['id']}: {q['question']}\n      queries: {'; '.join(q['queries'])}")
        choice = typer.prompt("Approve (a), edit (e) or cancel (c)?", default="a").strip().lower()
        if choice.startswith("c"):
            return a.cancel(v.run_id)
        if choice.startswith("e"):
            rows = []
            for q in plan["subquestions"]:
                new = typer.prompt(f"{q['id']} (empty line = drop it)", default=q["question"], show_default=False)
                if new.strip():
                    rows.append({"id": q["id"], "question": new.strip(),
                                 "queries": q["queries"] if new.strip() == q["question"] else None})
            while True:
                extra = typer.prompt("Add a sub-question (empty = done)", default="", show_default=False)
                if not extra.strip():
                    break
                rows.append({"question": extra.strip()})
            return a.approve_plan(v.run_id, rows, on_log=_say)
        return a.approve_plan(v.run_id, None, on_log=_say)
    return v


@app.command()
def research(question: str = typer.Argument(..., help="What to research, e.g. 'Compare EV battery makers in India'"),
             demo: bool = typer.Option(False, help="Use the offline fictional demo corpus (no network)."),
             review: bool = typer.Option(False, "--review", help="Review and edit the plan before research starts."),
             open_report: bool = typer.Option(False, "--open", help="Open the HTML report when done."),
             sources: str = typer.Option("", help="Comma list: web,news,wikipedia,arxiv,openalex,scholar,library"),
             no_llm: bool = typer.Option(False, "--no-llm", help="Extractive mode: no model calls at all.")):
    """Research a question and write a cited report."""
    a = _analyst(no_llm, sources)
    if a.get_llm() is None:
        typer.secho("No model configured (GEMINI_API_KEY not set): running in extractive mode.", fg=typer.colors.YELLOW)
    try:
        v = a.start(question, demo=demo, review=review, on_log=_say)
    except ValueError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(2)
    v = _review_loop(a, v)
    _finish(a, v, open_report)


@app.command()
def resume(run_id: str, open_report: bool = typer.Option(False, "--open")):
    """Continue a run that stopped (quota, budget, network) from its last finished step."""
    a = _analyst()
    v = a.resume(run_id, on_log=_say)
    v = _review_loop(a, v)
    _finish(a, v, open_report)


@app.command()
def plan(question: str, no_llm: bool = typer.Option(False, "--no-llm")):
    """Show the research plan for a question without running it (1 model call)."""
    from .agents.planner import plan as make_plan

    a = _analyst(no_llm)
    p = make_plan(question, a.get_llm(), a.cfg.sources, a.cfg.max_subquestions)
    typer.secho(f"{p.title}  ({p.method})", bold=True)
    if p.scope:
        typer.echo(p.scope)
    for q in p.subquestions:
        typer.echo(f"\n{q.id}: {q.question}\n    why: {q.why}\n    queries: {'; '.join(q.queries)}\n    sources: {', '.join(q.sources)}")


@app.command()
def runs(limit: int = 20):
    """List finished reports."""
    a = _analyst(True)
    for r in a.runs(limit):
        typer.echo(f"{r['id']}  {r['created'][:16]}  faith {r['faithfulness']:.2f}  {r['n_sources']:>2} src  "
                   f"{r['method']:<10} {r['title'][:70]}")


@app.command()
def show(run_id: str, log: bool = typer.Option(False, "--log", help="Show the run log instead.")):
    """Print a finished report as Markdown."""
    from .report import to_markdown

    a = _analyst(True)
    b = a.bundle(run_id)
    if log:
        typer.echo("\n".join(b.get("log", [])))
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        typer.echo(to_markdown(b))


@app.command()
def export(run_id: str, format: str = typer.Option("pdf", "--format", "-f", help="pdf | pptx | md | html | json"),
           open_file: bool = typer.Option(False, "--open")):
    """Export a report as PDF, PowerPoint slides, Markdown, HTML or the full JSON evidence bundle."""
    a = _analyst(True)
    path = a.export(run_id, format.lower())
    typer.echo(str(path))
    if open_file:
        webbrowser.open(path.resolve().as_uri())


@app.command()
def ingest(files: list[Path], title: str = "", published: str = typer.Option("", help="Publication date (YYYY-MM-DD)")):
    """Add your own documents to the library (searched in every run when 'library' is a source)."""
    a = _analyst(True)
    for f in files:
        try:
            d = a.ingest(f, title if len(files) == 1 else "", published)
        except (ValueError, OSError) as e:
            typer.secho(f"{f}: {e}", fg=typer.colors.RED)
            continue
        note = f" ({d['suspicious_lines']} instruction-like line(s) will be removed before use)" if d["suspicious_lines"] else ""
        typer.echo(f"Added {d['name']} as '{d['title']}' [{d['id']}], {len(d['text']):,} characters"
                   f"{', ' + str(len(d['page_starts'])) + ' pages' if d['page_starts'] else ''}{note}.")


@lib_app.command("list")
def library_list():
    a = _analyst(True)
    for d in a.library.docs():
        typer.echo(f"{d['id']}  {d['added']}  {d['title']}  ({d['name']}, {len(d['text']):,} chars)")


@lib_app.command("remove")
def library_remove(doc_id: str):
    a = _analyst(True)
    typer.echo("Removed." if a.library.remove(doc_id) else "No such document.")


# --------------------------------------------------------------------------- watch
@watch_app.command("add")
def watch_add(question: str, every: float = typer.Option(7, help="Days between runs."),
              demo: bool = typer.Option(False), run_now: bool = typer.Option(True, help="Run it once now as the baseline.")):
    """Follow a topic. The first run is the baseline that later runs are compared with."""
    from .watch import run_watch

    a = _analyst()
    wid = a.store.add_watch(question, every, demo)
    typer.echo(f"Watching #{wid} every {every:g} day(s): {question}")
    if run_now:
        v, _ = run_watch(a, a.store.watch(wid), on_log=_say)
        _finish(a, v, False)


@watch_app.command("list")
def watch_list():
    a = _analyst(True)
    for w in a.store.watches():
        n = len(a.store.watch_runs(w["id"]))
        typer.echo(f"#{w['id']}  every {w['every_days']:g}d  last {(w['last_run'] or 'never')[:16]}  {n} run(s)  {w['question']}")


@watch_app.command("run")
def watch_run(due_only: bool = typer.Option(True, "--due/--all", help="Only topics whose interval has passed."),
              watch_id: Optional[int] = typer.Option(None, "--id")):
    """Re-run watched topics and write a 'what's new' digest for each."""
    from .watch import due, run_watch

    a = _analyst()
    ws = [a.store.watch(watch_id)] if watch_id else (due(a.store.watches()) if due_only else a.store.watches())
    ws = [w for w in ws if w]
    if not ws:
        typer.echo("Nothing due.")
        return
    for w in ws:
        typer.secho(f"\n#{w['id']}: {w['question']}", bold=True)
        v, digest = run_watch(a, w, on_log=_say)
        if v.status != "done":
            typer.secho(f"  stopped: {v.error or v.status} (resume with: analyst resume {v.run_id})", fg=typer.colors.RED)
            continue
        if digest is None:
            typer.echo(f"  baseline saved ({v.run_id}).")
            continue
        sys.stdout.reconfigure(encoding="utf-8")
        typer.echo(digest.markdown())
        typer.echo(f"  saved: {a.cfg.reports_dir / v.run_id / 'whats-new.md'}")


@watch_app.command("stop")
def watch_stop(watch_id: int):
    a = _analyst(True)
    a.store.stop_watch(watch_id)
    typer.echo(f"Stopped watching #{watch_id}.")


@watch_app.command("schedule")
def watch_schedule(day: str = "MON", time: str = "08:00"):
    """Print the command that runs due topics weekly (Windows Task Scheduler or cron). Nothing is installed."""
    from .watch import schedule_commands

    cmds = schedule_commands(Path.cwd(), day, time)
    typer.echo("Windows (run once in a terminal):\n  " + cmds["windows"])
    typer.echo("\nLinux/macOS (add with `crontab -e`):\n  " + cmds["cron"])


# --------------------------------------------------------------------------- evaluation and diagnostics
@app.command("eval")
def eval_cmd(llm: bool = typer.Option(False, "--llm", help="Also run with the configured model (uses quota)."),
             scorer_only: bool = typer.Option(False, "--scorer-only")):
    """Score the faithfulness checker on labelled sentences, and the whole pipeline on the demo corpus."""
    from .evals import eval_demo, eval_scorer

    a = _analyst(not llm)
    model = a.get_llm() if llm else None
    typer.secho("Faithfulness scorer (28 hand-labelled sentences)", bold=True)
    for r in [eval_scorer()] + ([eval_scorer(model)] if model else []):
        typer.echo("  " + r.line())
        for m in r.misses:
            typer.echo(f"    missed: {m}")
        for x in r.alarms:
            typer.echo(f"    false alarm: {x}")
    if scorer_only:
        return
    typer.secho(f"\nEnd to end on the demo corpus ({'model' if model else 'extractive'})", bold=True)
    m, run_id = eval_demo(a, on_log=None)
    typer.echo(json.dumps(m, indent=1))
    typer.echo(f"report: {a.report_path(run_id, 'html')}")


@app.command()
def doctor():
    """Check each free source and the model configuration."""
    from .sources import make_connectors

    a = _analyst(True)
    cfg = a.cfg
    typer.echo(f"provider: {cfg.provider} · sources: {', '.join(cfg.sources)} · retrieval: {cfg.retrieval}")
    for kind, conn in make_connectors(cfg).items():
        try:
            hits = conn.search("sodium-ion battery", 2)
            msg = f"{len(hits)} result(s)" + (f" - {hits[0].title[:60]}" if hits else "")
            if kind == "library" and not hits:
                msg = f"{len(a.library.docs())} document(s) (add with `analyst ingest file.pdf`)"
        except Exception as e:
            msg = f"error: {e}"
        typer.echo(f"  {kind:<10} {msg}")


@app.command()
def usage():
    """Model calls today (cached answers are free)."""
    from .llm import UsageTracker

    a = _analyst(True)
    typer.echo(json.dumps(UsageTracker(a.cfg.usage_path).get_today(), indent=1) or "{}")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "primp", "ddgs", "trafilatura", "urllib3"):
        logging.getLogger(name).setLevel(logging.ERROR)
    app()


if __name__ == "__main__":
    main()
