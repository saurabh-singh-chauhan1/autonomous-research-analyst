"""Judge and Editor: the reflection loop on the written report.

- judge(): one batched call (light model) that labels every sentence against the quotes it cites:
  supported / partial / unsupported / contradicted. It is a second opinion next to the code checks, not a
  replacement for them (faithfulness.py combines the two).
- edit(): sentences scored unsupported (or uncited) go to the Editor with their evidence and the other claims
  of the same section. It rewrites each one to say only what the evidence says (it may re-cite), or deletes it.
  Code re-scores the rewrites; whatever still fails is removed from the report and listed in its appendix.
"""

from __future__ import annotations

from ..llm import LLM
from ..models import Claim, EditOut, JudgeOut, ReportSentence
from ..text import jaccard, truncate

JUDGE_SYSTEM = """You check citations in a research report. For each sentence you get the exact quotes from the
sources it cites. Label it:
- supported: everything the sentence states is in the quotes (paraphrase is fine);
- partial: the main point is supported but a detail (number, date, name, qualifier, cause) is not;
- unsupported: the quotes do not support it;
- contradicted: the quotes say something different.
A sentence that draws a conclusion ("X is best placed because ...") is supported when the quotes back every
reason it gives, partial when they back only some. Judge only against the quotes, not your own knowledge. Add a
short note for anything not 'supported'."""

EDIT_SYSTEM = """You are the editor of a research report. Each sentence below failed a citation check. Fix it:
- rewrite: a corrected sentence that states ONLY what its evidence supports (drop or correct unsupported numbers,
  names and causes; attribute single-source claims), citing the claim ids it now relies on. You may cite other
  claims from the 'available claims' list if they support the point better.
- delete: if nothing worth saying is supported.
Keep the report's tone: plain and precise. One sentence per rewrite, and it must not repeat another sentence
of the report."""


def judge(sentences: list[ReportSentence], claims: dict[str, Claim], llm: LLM) -> dict[str, str]:
    items = [s for s in sentences if s.cites]
    if not items:
        return {}
    rows = []
    for s in items:
        quotes = " | ".join(f"[{c}] \"{truncate(claims[c].quote, 320)}\"" for c in s.cites if c in claims)
        rows.append(f"{s.id}: {s.text}\n    quotes: {quotes}")
    out = llm.structured(system=JUDGE_SYSTEM, prompt="\n".join(rows), schema=JudgeOut, effort="low", max_tokens=6000)
    valid = {s.id for s in items}
    return {i.id: i.label for i in out.items if i.id in valid}


def edit(failing: list[ReportSentence], claims: dict[str, Claim], section_claims: dict[str, list[str]],
         llm: LLM) -> dict[str, tuple[str, str, list[str]]]:
    """Returns {sentence id: (action, text, cites)}. `section_claims` maps sentence id -> claim ids nearby."""
    rows = []
    for s in failing:
        cited = "\n".join(f"      [{c}] {claims[c].text} | quote: \"{truncate(claims[c].quote, 260)}\""
                          for c in s.cites if c in claims) or "      (none)"
        nearby = [c for c in section_claims.get(s.id, []) if c not in s.cites and c in claims]
        nearby = sorted(nearby, key=lambda c: jaccard(claims[c].text, s.text), reverse=True)[:5]
        avail = "\n".join(f"      [{c}] {claims[c].text}" for c in nearby) or "      (none)"
        rows.append(f"{s.id}: {s.text}\n   problems: {'; '.join(s.reasons) or s.verdict}\n   cited evidence:\n{cited}\n"
                    f"   available claims:\n{avail}")
    out = llm.structured(system=EDIT_SYSTEM, prompt="\n\n".join(rows), schema=EditOut, effort="medium", max_tokens=5000)
    ids = {s.id for s in failing}
    return {e.id: (e.action, e.text.strip(), [c for c in e.cites if c in claims]) for e in out.edits if e.id in ids}
