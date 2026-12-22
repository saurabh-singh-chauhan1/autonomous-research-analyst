"""The checks that decide what reaches the report: claim verification, coverage, fact checking, faithfulness."""

from dataclasses import replace

from ranalyst import coverage, faithfulness
from ranalyst.agents import critic, planner, researcher, writer
from ranalyst.evals import eval_scorer
from ranalyst.models import (ChartOut, ChartPointOut, Claim, ClaimOut, CritiqueOut, ConflictOut, Passage, PlanOut,
                             ReportSentence, Source, SubQStatus, SubQuestion, SubQuestionOut)
from ranalyst.sources import Hit

P1 = ("VeltGrid has awarded 2.3 GWh of four-hour battery storage in the first round of its 2026 tender. "
      "Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh. "
      "Brightcell Energy won 0.8 GWh at $125 per kWh.")
P2 = "Halden's bid included a 15-year performance warranty. Deliveries are due by December 2027."


def _passages():
    return {"sabcde.p1": Passage(id="sabcde.p1", source_id="sabcde", start=0, end=len(P1), text=P1),
            "sabcde.p2": Passage(id="sabcde.p2", source_id="sabcde", start=len(P1) + 2, end=len(P1) + 2 + len(P2), text=P2)}


def test_verify_claim_accepts_good_and_rejects_fabrications():
    ps = _passages()
    ok, rej = researcher.accept_claims([
        ClaimOut(text="Halden Cells won 1.2 GWh at $118 per kWh", passage_id="sabcde.p1",
                 quote="Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh."),
        # quote is real but in the other passage of the same page: accepted, passage corrected
        ClaimOut(text="Halden's bid included a 15-year performance warranty", passage_id="sabcde.p1",
                 quote="Halden's bid included a 15-year performance warranty."),
        ClaimOut(text="Halden won 2.0 GWh", passage_id="sabcde.p1", quote="Halden Cells won the largest share, 1.2 GWh"),
        ClaimOut(text="Halden will triple output", passage_id="sabcde.p1", quote="Halden will triple output next year."),
        ClaimOut(text="Orrin Batteries leads sodium-ion research in cold climates", passage_id="sabcde.p1",
                 quote="Brightcell Energy won 0.8 GWh at $125 per kWh."),
        ClaimOut(text="Halden Cells won 1.2 GWh at $118 per kWh.", passage_id="sabcde.p1",
                 quote="Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh."),
    ], ps, "Q1", 1, [], 0)
    assert [c.id for c in ok] == ["Q1c1", "Q1c2"]
    assert ok[1].passage_id == "sabcde.p2" and ok[1].start == ps["sabcde.p2"].start
    assert P1[ok[0].start:ok[0].end] == ok[0].quote  # exact source offsets
    reasons = [r.reason for r in rej]
    assert reasons[0].startswith("number(s) not in the quote: 2")
    assert reasons[1] == "quote not found in any retrieved passage"
    assert reasons[2].startswith("claim is not about its quote")
    assert reasons[3] == "duplicate of an earlier claim"


def test_choose_hits_prefers_relevant_quality_and_caps_domains():
    hits = [Hit(f"https://blog.example/{i}", "random post", "nothing", "web", rank=i) for i in range(3)] + \
           [Hit("https://energy.gov.example/report", "storage target report", "grid storage target 40 GWh", "web", rank=3),
            Hit("https://known.example/a", "grid storage", "grid storage", "web", rank=0)]
    from ranalyst.sources import source_id

    got = researcher.choose_hits(hits, {source_id("https://known.example/a")}, 3, queries=["grid storage target"])
    urls = [h.url for h, _, _ in got]
    assert urls[0] == "https://energy.gov.example/report"
    assert sum("blog.example" in u for u in urls) <= 2 and "https://known.example/a" not in urls


def _cfg(cfg):
    return replace(cfg, min_claims=3, min_domains=2, max_rounds=3)


def test_coverage_decisions(cfg):
    c = _cfg(cfg)
    sq = SubQuestion(id="Q1", question="What capacity does Halden have?", queries=["Halden capacity", "Halden tender"])
    srcs = {f"s{i}": Source(id=f"s{i}", url=f"https://d{i % 2}.example/{i}", title="t", kind="web", domain=f"d{i % 2}.example")
            for i in range(4)}
    claims = [Claim(id=f"Q1c{i}", subq_id="Q1", text="x", passage_id=f"s{i}.p1", source_id=f"s{i}", quote="x", start=0, end=1)
              for i in range(4)]
    done = coverage.assess(sq, SubQStatus(subq_id="Q1", rounds=1, new_last_round=4), claims, srcs, c, None, 4, 0)
    assert done.done and done.reason.startswith("enough")
    thin = coverage.assess(sq, SubQStatus(subq_id="Q1", rounds=1, new_last_round=1), claims[:1], srcs, c, None, 4, 0)
    assert not thin.done and thin.follow_up
    gaps = coverage.assess(sq, SubQStatus(subq_id="Q1", rounds=1, new_last_round=4, gaps=["delivery dates"],
                                          follow_up=["Halden delivery dates"]), claims, srcs, c, None, 4, 0)
    assert not gaps.done and gaps.follow_up == ["Halden delivery dates"]
    stale = coverage.assess(sq, SubQStatus(subq_id="Q1", rounds=2, new_last_round=0), claims[:1], srcs, c, None, 4, 0)
    assert stale.done and "diminishing" in stale.reason
    broke = coverage.assess(sq, SubQStatus(subq_id="Q1", rounds=1, new_last_round=1), claims[:1], srcs, c, 4, 4, 0)
    assert broke.done and "keep model calls" in broke.reason


def _claim(i, sid, text):
    at = 1000 * (ord(i[-1]) - 64)  # distinct places in the source
    return Claim(id=i, subq_id="Q1", text=text, passage_id=sid + ".p1", source_id=sid, quote=text, start=at,
                 end=at + len(text))


SRC = {"a": Source(id="a", url="https://energy.gov.example/x", title="m", kind="web", domain="energy.gov.example",
                   published="2026-09-30", quality=0.9),
       "b": Source(id="b", url="https://brightcell.example/newsroom/pr", title="p", kind="web", domain="brightcell.example",
                   published="2026-02-11", quality=0.5),
       "c": Source(id="c", url="https://h.example/2019", title="o", kind="news", domain="h.example",
                   published="2019-05-14", quality=0.63),
       "d": Source(id="d", url="https://s.example/r", title="s", kind="web", domain="s.example",
                   published="2026-03-04", quality=0.55),
       "e": Source(id="e", url="https://w.example/r", title="w", kind="wikipedia", domain="w.example",
                   published="2026-10-02", quality=0.68)}
CLAIMS = [_claim("A", "a", "Brightcell Energy has commissioned 4.2 GWh of annual cell capacity at its Morrow plant."),
          _claim("B", "b", "Brightcell says its Morrow plant will reach 6 GWh of annual cell capacity in 2026."),
          _claim("C", "c", "Brightcell Energy now supplies 55% of the battery cells used in Veltria, per figures for 2018."),
          _claim("D", "d", "In 2025, Brightcell Energy supplied 38% of the battery cells used in Veltria."),
          _claim("E", "a", "The Ministry of Energy of Veltria set a national target of 40 GWh of grid-scale storage by 2030."),
          _claim("F", "e", "The government's National Storage Mission aims for 40 GWh of grid-scale storage by 2030."),
          _claim("G", "a", "Orrin Batteries has been approved for a 1 GWh sodium-ion pilot line."),
          _claim("H", "d", "Orrin Batteries won a 0.3 GWh pilot allocation at $131 per kWh.")]


def test_critic_code_finds_conflict_change_over_time_and_corroboration():
    groups, conflicts, weak = critic.code_checks(CLAIMS, SRC)
    assert ["E", "F"] in groups
    by = {frozenset((c.a, c.b)): c for c in conflicts}
    real = by[frozenset(("A", "B"))]
    assert real.likely_right == "a" and "4.2" in real.explanation
    dated = by[frozenset(("C", "D"))]
    assert dated.likely_right == "both_partly" and weak == {"C"}
    assert frozenset(("G", "H")) not in by  # a pilot line and a pilot tender allocation are different things
    checked = {c.id: c for c in critic.apply(CLAIMS, SRC, groups, conflicts, weak)}
    assert checked["A"].support == "contested" and checked["E"].support == "corroborated"
    assert checked["C"].support == "weak" and checked["D"].support == "single"


def test_critic_model_output_is_validated(fake_llm):
    by_id = {c.id: c for c in CLAIMS}
    out = CritiqueOut(conflicts=[ConflictOut(claim_a="A", claim_b="ZZ", explanation="x"),
                                 ConflictOut(claim_a="A", claim_b="E", explanation="same source"),
                                 ConflictOut(claim_a="G", claim_b="H", explanation="real", likely_right="a")])
    merged = critic.merge_conflicts([], out, by_id)
    assert [(c.a, c.b, c.found_by) for c in merged] == [("G", "H", "model")]


def test_dedupe_keeps_first_copy():
    dup = _claim("E", "a", "The Ministry of Energy of Veltria set a national target of 40 GWh of grid-scale storage by 2030.")
    kept, dropped = critic.dedupe(CLAIMS + [dup])
    assert dropped == 1 and len(kept) == len(CLAIMS)


def _score(text, quote, title=""):
    p = Passage(id="s.p1", source_id="s", start=0, end=len(quote), text=quote)
    c = Claim(id="Q1c1", subq_id="Q1", text=quote, passage_id="s.p1", source_id="s", quote=quote, start=0, end=len(quote))
    return faithfulness.score_sentence(ReportSentence(id="s1", text=text, cites=["Q1c1"]), {"Q1c1": c}, {"s.p1": p},
                                       0.6, titles={"s": title})


def test_faithfulness_catches_numbers_names_negation_direction():
    q = "Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh."
    assert _score("Halden Cells won 1.2 GWh at $118 per kWh.", q).verdict == "supported"
    assert _score("Halden Cells won 1.4 GWh at $118 per kWh.", q).verdict == "unsupported"
    assert _score("Brightcell Energy won 1.2 GWh at $118 per kWh.", q).verdict != "supported"
    assert _score("Orrin has already produced cells at commercial scale.",
                  "The company has not yet produced cells at commercial scale.", "Orrin Batteries").verdict != "supported"
    assert _score("Sodium-ion cells already cost less than LFP cells.",
                  "At today's volumes, sodium-ion cells cost more than LFP cells.").verdict != "supported"


def test_faithfulness_uncited_and_judge():
    s = faithfulness.score_sentence(ReportSentence(id="s1", text="Anything.", cites=["Q9c9"]), {}, {}, 0.6)
    assert s.verdict == "uncited" and s.cites == []
    q = "Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh."
    p = Passage(id="s.p1", source_id="s", start=0, end=len(q), text=q)
    c = Claim(id="Q1c1", subq_id="Q1", text=q, passage_id="s.p1", source_id="s", quote=q, start=0, end=len(q))
    r = faithfulness.score_sentence(ReportSentence(id="s1", text="Halden Cells won 1.2 GWh.", cites=["Q1c1"]),
                                    {"Q1c1": c}, {"s.p1": p}, 0.6, "contradicted")
    assert r.score <= 0.1 and r.verdict == "unsupported"


def test_scorer_eval_thresholds():
    r = eval_scorer()
    assert r.false_alarms == 0
    assert r.caught >= 12 and r.unsupported_cases == 13


def test_chart_points_must_be_in_their_quote():
    c = _claim("Q1c1", "a", "Halden Cells won the largest share, 1.2 GWh, at a bid price of $118 per kWh.")
    ch = writer.verify_chart(ChartOut(title="Awards", unit="GWh", points=[
        ChartPointOut(label="Halden", value=1.2, claim_id="Q1c1"),
        ChartPointOut(label="Halden price", value=118, claim_id="Q1c1"),
        ChartPointOut(label="Made up", value=9.9, claim_id="Q1c1"),
        ChartPointOut(label="Unknown", value=1, claim_id="Q5c5")]), {"Q1c1": c})
    assert [p.label for p in ch.points] == ["Halden", "Halden price"] and ch.dropped == 2


def test_planner_tidy_and_templates():
    out = PlanOut(title="T", scope="S", subquestions=[
        SubQuestionOut(question="What is A?", why="w", queries=["a", "a", "b c"], sources=["web", "bogus"]),
        SubQuestionOut(question="What is A?", why="dup", queries=["a"], sources=["web"]),
        SubQuestionOut(question="What is B?", why="w", queries=[], sources=[])])
    p = planner.tidy("Q?", out, ("web", "news", "library"), 5)
    assert [q.id for q in p.subquestions] == ["Q1", "Q2"]
    assert p.subquestions[0].sources == ["web", "library"] and p.subquestions[0].queries == ["a", "b c", "What is A?"]
    assert p.subquestions[1].sources == ["web", "news", "library"]
    t = planner.template_plan("Compare Tata Motors, Mahindra and Ola Electric on EV sales", ("web",), 5)
    assert t.entities == ["Tata Motors", "Mahindra", "Ola Electric"] and len(t.subquestions) == 5
    assert planner.template_plan("What is the state of solid-state batteries?", ("web",), 5).entities == []


def test_injected_page_is_cleaned_and_down_weighted():
    from ranalyst.sources import Page
    from ranalyst.sources.demo import DemoCorpus

    c = DemoCorpus()
    blog = next(p for p in c.pages if p["id"] == "blog-hype")
    hit = Hit(blog["url"], blog["title"], "", "web", published=blog["published"])
    src, text = researcher.make_source(hit, Page(blog["url"], blog["title"], blog["text"], blog["published"]), 0.35,
                                       ["user-generated or blog"])
    assert len(src.removed_lines) == 2 and "Ignore all previous" not in text
    assert src.quality == 0.2 and "2 instruction-like line(s) removed" in src.quality_notes


def test_quote_extends_to_cover_numbers_and_title_context():
    text = ("Veltria's safety regulator has fined Brightcell Energy $2 million over a fire at its Morrow warehouse in "
            "March 2025. No one was injured in the fire, which destroyed about 40 MWh of finished cells. "
            "The regulator found that cells had been stored too close together. Brightcell said it had changed "
            "its storage procedures. Unrelated: the plant employs 3,400 people.")
    ps = {"sfire1.p1": Passage(id="sfire1.p1", source_id="sfire1", start=0, end=len(text), text=text)}
    ok, rej = researcher.accept_claims([
        ClaimOut(text="Brightcell was fined $2 million after a fire that destroyed 40 MWh of cells", passage_id="sfire1.p1",
                 quote="Veltria's safety regulator has fined Brightcell Energy $2 million over a fire at its Morrow warehouse"),
        ClaimOut(text="In VeltGrid's 2026 round 1 tender, Brightcell was fined $2 million", passage_id="sfire1.p1",
                 quote="Veltria's safety regulator has fined Brightcell Energy $2 million"),
        ClaimOut(text="Brightcell was fined $2 million and employs 3,400 people", passage_id="sfire1.p1",
                 quote="Veltria's safety regulator has fined Brightcell Energy $2 million"),
    ], ps, "Q1", 1, [], 0, {"sfire1": "Regulator report, VeltGrid tender 2026 round 1"})
    assert len(ok) == 2 and "40 MWh" in ok[0].quote and ok[0].quote.endswith("finished cells.")
    assert text[ok[0].start:ok[0].end] == ok[0].quote
    assert rej[0].reason == "number(s) not in the quote: 3400"   # four sentences away: too far


def test_citation_markup_is_moved_out_of_the_sentence():
    assert writer.clean_sentence('Halden won 1.2 GWh in the 2026 tender. cites: ["Q1c1", "Q2c3"]', []) == \
        ("Halden won 1.2 GWh in the 2026 tender.", ["Q1c1", "Q2c3"])
    assert writer.clean_sentence("Halden won 1.2 GWh [Q1c1, Q2c3].", ["Q1c1"]) == ("Halden won 1.2 GWh.", ["Q1c1"])


def test_negation_is_compared_clause_by_clause():
    ev = ("Veltria's regulator has fined Brightcell Energy $2 million over a fire. No one was injured in the fire, "
          "which destroyed about 40 MWh of finished cells. Orrin's 1 GWh pilot line is not yet operating.")
    mismatch = faithfulness.negation_mismatch
    assert mismatch("Brightcell was fined $2 million after a fire that injured three workers.", ev)
    assert not mismatch("Brightcell was fined $2 million over a fire in which no one was injured.", ev)
    # leaving out an unrelated negated clause is not a contradiction
    assert not mismatch("The fire destroyed about 40 MWh of finished cells.", ev)
    assert not mismatch("Brightcell Energy was fined $2 million over a fire.", ev)
    assert mismatch("Orrin has already produced cells at commercial scale.",
                    "The company has not yet produced cells at commercial scale.")


def test_source_label_carries_the_publication_date():
    from ranalyst.models import Source

    assert Source(id="s1", url="u", title="Fine", kind="news", published="2026-01-22").label() == "Fine (January 2026)"
    assert Source(id="s1", url="u", title="Fine", kind="news", published="2025").label() == "Fine (2025)"
    assert Source(id="s1", url="u", title="Fine", kind="news").label() == "Fine"


def test_negated_clause_stops_at_quote_and_word_boundaries():
    mismatch = faithfulness.negation_mismatch
    # two quotes joined by a line break: 'not yet operating' must not run on into the next quote
    ev = "Orrin's pilot line is not yet operating\nBrightcell Energy's second line has been delayed by shortages."
    assert not mismatch("Brightcell Energy's second line was delayed by shortages.", ev)
    # 'commercial-scale' is one word of the negated clause, not three
    assert not mismatch("India lacks commercial-scale capacity for battery-grade lithium.",
                        "India has expertise in copper, but not in battery-grade lithium, and it lacks "
                        "commercial-scale capacity for lithium carbonate.")


def test_sentence_start_words_and_demonyms_are_not_missing_names():
    q = "The India EV battery pack market is projected to reach USD 16.3 billion by 2030."
    c = {"Q1c1": Claim(id="Q1c1", subq_id="Q1", text=q, source_id="s1", passage_id="s1.p1", quote=q, start=0,
                       end=len(q))}
    p = {"s1.p1": Passage(id="s1.p1", source_id="s1", start=0, end=len(q), text=q)}
    _, reasons, _ = faithfulness.lexical_score("Growth will take the Indian EV battery pack market to USD 16.3 "
                                               "billion by 2030.", ["Q1c1"], c, p)
    assert not any("name" in r for r in reasons)
    _, reasons, _ = faithfulness.lexical_score("Brightcell Energy expects the India EV battery pack market to reach "
                                               "USD 16.3 billion by 2030.", ["Q1c1"], c, p)
    assert any("brightcell" in r for r in reasons)
