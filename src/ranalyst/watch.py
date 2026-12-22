"""Follow a topic: re-run a question on a schedule and report what changed.

`analyst watch add "question" --every 7` stores the topic. `analyst watch run --due` (run it from Task Scheduler
or cron; `analyst watch schedule` prints the command) re-runs every topic whose interval has passed:
- with the SAME sub-questions as last time, so the two runs are comparable,
- re-fetching pages older than the interval (search results are always live),
then compares the new evidence with the previous run's:
- new sources, and new facts (claims with no close match in the previous run),
- changed facts: the same statement about the same thing with different numbers ('4 GWh' -> '4.6 GWh'),
- facts no longer found.
The digest is saved next to the report (whats-new.md) and shown in the app.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .models import Claim, Source
from .text import jaccard, numbers, number_matches


@dataclass
class Change:
    kind: str           # new | changed | gone
    text: str
    before: str = ""
    source: str = ""
    url: str = ""


@dataclass
class Digest:
    question: str
    previous_run: str
    new_run: str
    previous_date: str
    new_sources: list[Source] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.new_sources and not self.changes

    def markdown(self) -> str:
        out = [f"# What's new: {self.question}", "",
               f"Compared with the run of {self.previous_date[:10]} (`{self.previous_run}`) -> `{self.new_run}`.", ""]
        if self.empty:
            return "\n".join(out + ["No new sources and no changed facts.", ""])
        groups = [("changed", "Changed facts"), ("new", "New facts"), ("gone", "No longer found")]
        for kind, title in groups:
            rows = [c for c in self.changes if c.kind == kind]
            if not rows:
                continue
            out += [f"## {title}", ""]
            for c in rows:
                if kind == "changed":
                    out.append(f"- **Now:** {c.text}  \n  **Before:** {c.before}  \n  _{c.source}_")
                else:
                    out.append(f"- {c.text} _({c.source})_")
            out.append("")
        if self.new_sources:
            out += ["## New sources", ""] + [f"- [{s.title}]({s.url}) · {s.domain} · {s.published or 'n.d.'}"
                                              for s in self.new_sources] + [""]
        return "\n".join(out)


def _claims(bundle: dict) -> list[Claim]:
    return [Claim.model_validate(c) for c in bundle.get("claims", [])]


def _sources(bundle: dict) -> dict[str, Source]:
    return {k: Source.model_validate(v) for k, v in bundle.get("sources", {}).items()}


def _names(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}", text)}


def diff(old: dict, new: dict) -> Digest:
    oc, nc = _claims(old), _claims(new)
    os_, ns = _sources(old), _sources(new)
    d = Digest(new["report"]["question"], old["report"]["run_id"], new["report"]["run_id"], old["report"]["created"])
    old_urls = {s.url for s in os_.values()}
    d.new_sources = [s for s in ns.values() if s.url not in old_urls]
    matched_old = set()
    for c in nc:
        best, score = None, 0.0
        for o in oc:
            j = jaccard(c.text, o.text)
            if j > score:
                best, score = o, j
        src = ns.get(c.source_id)
        where = f"{src.domain}, {src.published or 'n.d.'}" if src else ""
        url = src.url if src else ""
        if best is not None and (score >= 0.85 or (score >= 0.4 and _names(c.text) & _names(best.text))):
            matched_old.add(best.id)
            nn, on = numbers(c.text, keep_years=False), numbers(best.text, keep_years=False)
            if nn and on and not all(number_matches(v, on) for v in nn):
                d.changes.append(Change("changed", c.text, best.text, where, url))
            continue
        d.changes.append(Change("new", c.text, source=where, url=url))
    for o in oc:
        if o.id in matched_old:
            continue
        if any(jaccard(o.text, c.text) >= 0.4 for c in nc):
            continue
        src = os_.get(o.source_id)
        if o.id in set(old.get("cited", [])):  # only report facts the old report actually used
            d.changes.append(Change("gone", o.text, source=f"{src.domain}" if src else ""))
    return d


def due(watches: list[dict], now: datetime | None = None) -> list[dict]:
    now = now or datetime.now()
    out = []
    for w in watches:
        if not w["last_run"]:
            out.append(w)
            continue
        last = datetime.fromisoformat(w["last_run"])
        if now - last >= timedelta(days=float(w["every_days"])) - timedelta(minutes=30):
            out.append(w)
    return out


def run_watch(analyst, watch: dict, on_log=None):
    """Runs one watched topic; returns (RunView, Digest | None)."""
    from .models import Plan

    prev = analyst.store.bundle(watch["last_run_id"]) if watch.get("last_run_id") else None
    analyst.page_max_age = float(watch["every_days"])
    plan = Plan.model_validate(prev["plan"]) if prev else None
    analyst._watch_id = watch["id"]
    try:
        v = analyst.start(watch["question"], demo=bool(watch.get("demo")), review=False, plan=plan, on_log=on_log)
    finally:
        analyst._watch_id = None
        analyst.page_max_age = None
    if v.status != "done":
        return v, None
    analyst.store.touch_watch(watch["id"], v.run_id)
    if prev is None:
        return v, None
    digest = diff(prev, analyst.bundle(v.run_id))
    out = analyst.cfg.reports_dir / v.run_id / "whats-new.md"
    out.write_text(digest.markdown(), encoding="utf-8")
    return v, digest


def schedule_commands(project_dir: Path, weekday: str = "MON", time: str = "08:00") -> dict[str, str]:
    proj = str(project_dir.resolve())
    return {
        "windows": f'schtasks /Create /SC WEEKLY /D {weekday} /ST {time} /TN "ResearchAnalystWatch" '
                   f'/TR "cmd /c cd /d \\"{proj}\\" && uv run analyst watch run --due"',
        "cron": f"{time.split(':')[1]} {int(time.split(':')[0])} * * 1 cd '{proj}' && uv run analyst watch run --due",
        "python": sys.executable,
    }

