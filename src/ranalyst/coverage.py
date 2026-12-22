"""Deciding when a sub-question has been researched enough. Decided in code, with the reason logged.

A sub-question is done when ANY of these holds:
- enough evidence: >= min_claims verified claims from >= min_domains independent sites, and the researcher
  reported no gaps (or one more round would not be affordable),
- diminishing returns: the last follow-up round added no new verified claim,
- out of rounds (max_rounds), or
- out of budget: the remaining model calls are reserved for the critic, writer, judge and editor.

Otherwise it gets another round, searched with the researcher's follow-up queries (or, without a model,
queries built from the gaps in code: more sources when evidence is thin, more sites when it is one-sided).
"""

from __future__ import annotations

from .models import Claim, Source, SubQStatus, SubQuestion
from .sources.quality import domain_of


def assess(subq: SubQuestion, status: SubQStatus, claims: list[Claim], sources: dict[str, Source], cfg,
           budget_left: int | None, reserve: int, pending: int) -> SubQStatus:
    """`pending` is how many other sub-questions also want another round (they share the budget)."""
    mine = [c for c in claims if c.subq_id == subq.id]
    domains = {sources[c.source_id].domain or domain_of(sources[c.source_id].url) for c in mine if c.source_id in sources}
    st = status.model_copy(update={"claims": len(mine), "domains": len(domains),
                                   "sources": len({c.source_id for c in mine})})
    enough = st.claims >= cfg.min_claims and st.domains >= cfg.min_domains
    affordable = budget_left is None or budget_left - reserve - pending >= 1
    if enough and not st.gaps:
        return _done(st, f"enough: {st.claims} verified claims from {st.domains} sites")
    if st.rounds >= 2 and st.new_last_round == 0:
        return _done(st, "diminishing returns: the last round added no new verified claim")
    if st.rounds >= cfg.max_rounds:
        return _done(st, f"stopped after {st.rounds} round(s)" + ("" if enough else
                     f" with thin evidence ({st.claims} claims, {st.domains} sites)"))
    if not affordable:
        return _done(st, "stopped to keep model calls for checking and writing" + ("" if enough else
                     f" (thin evidence: {st.claims} claims, {st.domains} sites)"))
    if enough and st.gaps:
        why = f"{st.claims} claims from {st.domains} sites, but gaps remain: {'; '.join(st.gaps[:2])}"
    else:
        why = f"thin evidence ({st.claims} claims from {st.domains} sites)"
    queries = [q for q in st.follow_up if q.strip()] or fallback_queries(subq, st)
    return st.model_copy(update={"done": False, "reason": "another round: " + why, "follow_up": queries[:3]})


def _done(st: SubQStatus, reason: str) -> SubQStatus:
    return st.model_copy(update={"done": True, "reason": reason, "follow_up": []})


def fallback_queries(subq: SubQuestion, st: SubQStatus) -> list[str]:
    base = subq.queries[0] if subq.queries else subq.question
    qs = [f"{g[:60]} {base}"[:110] for g in st.gaps[:2]]
    if st.domains < 2:
        qs.append(f"{base} report analysis")
    if st.claims < 3:
        qs.append(f"{base} data figures")
    if len(subq.queries) > 1:
        qs.append(subq.queries[1] + " latest")
    return list(dict.fromkeys(qs))[:3]
