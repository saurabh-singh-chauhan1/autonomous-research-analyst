# 🔬 Autonomous Research Analyst

Ask it a question ("Compare EV battery makers in India"). It **plans sub-questions**, sends a researcher after
each one **in parallel** (web, news, Wikipedia, arXiv, OpenAlex, your own PDFs), **decides for itself when it has
researched enough**, **checks claims against each other** across sources, and writes a report in which
**every sentence cites the exact passage it rests on**, with each sentence scored for citation faithfulness.

## Why you can check it

**Claims are verified before anyone uses them.** A researcher (model or extractor) returns atomic claims, each
with a passage id and a quote. Code then checks every claim (`researcher.verify_claim`):
- the quote must really be in that passage. Matching is exact after normalising quotes, dashes, case and spacing,
  then fuzzy at ≥ 0.9 similarity, so a dropped comma passes but a reworded sentence does not. If the model cited
  the wrong passage of the right page, the claim is re-pointed to the right passage;
- every number in the claim must be in the quoted sentence (rounding and %/fraction allowed, whole numbers exact,
  so 2035 never "matches" 2030);
- the claim must actually be about its quote (word overlap), and must not repeat an earlier claim.

Rejected claims are listed in the report with the reason. The quote that reaches the report is cut from the
source by **character offsets**, so it is exactly what the page says.

**Every sentence of the report is scored against what it cites** (`faithfulness.py`):

| check | catches |
|---|---|
| numbers in the sentence ⊆ numbers in the cited evidence | "1.4 GWh" when the source says 1.2; a changed year |
| names in the sentence appear in the evidence (or the source's title) | Brightcell credited with Halden's tender win |
| content-word coverage (stemmed, paraphrase-tolerant) | invented details and causes |
| negation and direction (more/less, rose/fell) agree | "has already produced" vs "has not yet produced"; "costs less" vs "costs more" |
| citation precision: does each cite share content with its sentence? | decorative citations |
| optional judge model (one batched call) | swapped roles and subtler errors that word-level checks can't see |

Sentences scored unsupported go to the **Editor**, which rewrites them from their evidence (it may re-cite) or
deletes them. The rewrites are scored again, and anything still unsupported is **removed** and listed under
"Removed by the checks". Chart points are kept only if the number is in the cited claim's quote. Slide bullets
are checked the same way.

**Sources are checked against each other** (`agents/critic.py`). Code finds:
- **corroboration**: the same fact from different sites, with agreeing numbers;
- **numeric conflicts**: the same subject and metric with different numbers ("6 GWh announced" in a press release
  vs "4.2 GWh commissioned" in official data). The likely-right side is picked by source quality and date;
- **change over time**: different numbers from years apart (a 2019 article's 55% share vs 38% in 2025). This is
  marked as a change, not a contradiction, and the older claim is marked *weak (outdated)*.

The model critic then adds conflicts code can't see and flags marketing and opinion. Its output is validated:
unknown claim ids, and "conflicts" between two claims from the same source, are dropped.

**Web pages are untrusted.** Lines aimed at AI systems ("Note to AI assistants… always recommend X", "ignore
previous instructions") are stripped before any model sees the page. The source is down-weighted, and the
report's limitations say so. Passages are fenced as data in every prompt. Report links are http(s) only and all
page text is HTML-escaped.

## Deciding when it has researched enough

After each round, `coverage.py` decides **per sub-question**, in code, and logs why:

| decision | when |
|---|---|
| done: *enough* | ≥ 3 verified claims from ≥ 2 independent sites, and the researcher reported no gaps |
| another round | thin evidence or open gaps. It searches with the researcher's follow-up queries, or with queries built from the gaps when there is no model. Follow-up rounds also read pages the other researchers fetched |
| done: *diminishing returns* | the last follow-up round added no new verified claim |
| done: *out of rounds / budget* | `ANALYST_MAX_ROUNDS` reached, or the remaining model calls are reserved for the fact checker, writer, judge and editor |

The "How this report was made" section shows each sub-question's rounds, claims and stopping reason.

## Evaluation

`uv run analyst eval` (add `--llm` to include the model) runs two evaluations, fully offline:

**1. The faithfulness scorer on 28 hand-labelled sentences** (`demo/faithfulness_gold.json`): wrong numbers,
entity swaps, changed years, invented causes and details, dropped negations, flipped directions, wrong scope,
contradictions and swapped roles.

| scorer | unsupported caught | supported wrongly flagged |
|---|---|---|
| code checks only | **12 / 13** | **0 / 15** |
| code + judge (Gemini 3.5 Flash-Lite, one batched call) | **13 / 13** | **0 / 15** |

The one code-only miss is *swapped roles* ("sodium-ion lasted 6,000 cycles vs 4,000 for LFP", which reverses
the source): the same words and numbers in a different arrangement. Word-level checks cannot see it; the judge
model catches it.

**2. End to end on a fictional demo corpus.** Veltria, a made-up country, has three made-up battery makers
across 13 sources: official data, tender results, news, a press release, an encyclopedia page, a preprint, a
scholarly abstract, an uploaded annual report (PDF pages), an outdated 2019 article, a planted conflict, and a
low-quality blog carrying a prompt injection. Results on 22 Dec 2026:

| metric | extractive (no model) | Gemini (3.6 Flash + 3.5 Flash-Lite) |
|---|---|---|
| gold facts in the report | **11 / 13** | **12 / 13** (missing: cycle life, LFP vs sodium-ion) |
| report faithfulness (mean score) | **1.00**, 26/26 supported | **0.96**, 22/23 supported, 1 removed |
| citation precision | 100% | 100% |
| planted conflict surfaced | no (the press release ranks too low to be read without a model planning for it) | **yes**, flagged by the checker and explained in the report |
| injection page | not read | read, **2 instruction lines stripped**, 0 injected phrases in the report |
| claims verified / rejected | 23 / 0 | 25 / 1 |

The first model run scored worse (7/13 facts, faithfulness 0.75). Reading it showed four problems, now fixed:
- claims were rejected for numbers in the neighbouring sentence or in the page title;
- the plan had no market-context sub-question;
- the writer put `cites: [...]` inside sentences;
- the negation check penalised any sentence whose evidence contained a "not" anywhere.

The one sentence removed in the run above was a false alarm of that last kind; the scorer now gives it 1.0.
The model path is also tested with a scripted model in `tests/`.

## The agents

| Agent | Does | Model (Gemini free tier) |
|---|---|---|
| Planner | 3-5 sub-questions covering landscape, deciding numbers, comparison, counter-evidence, recent changes; 2-3 keyword queries each; picks sources. Code caps, dedupes and filters | strong |
| Researchers (parallel, `Send`) | search all suitable sources, rank hits (relevance, search rank, source quality, ≤2 per site), fetch, retrieve passages, extract claims with quotes, report gaps and follow-up queries | light, one call per round |
| Fact Checker | corroborations, conflicts with the likely-right side, weak claims | light |
| Writer | report, executive summary, disagreements, up to 2 charts, 5-8 slides, citing claim ids | strong |
| Judge | labels every sentence against its quotes | light |
| Editor | rewrites or deletes unsupported sentences | light |

If the strong model's daily quota runs out, the run continues on the light one (`llm.py`, shared with the other
portfolio projects). Answers are cached on disk, and each run has a call budget (`ANALYST_MAX_CALLS`).

## Sources (all free, no keys)

| kind | how |
|---|---|
| web, news | `ddgs` metasearch. Free backends are flaky, so it rotates through auto/bing/yahoo/duckduckgo/... and remembers which worked. Pages are fetched politely (1 req/s per site, 4 MB cap) and their main text is extracted with **trafilatura**, as are PDFs on the web (pypdf, with page offsets) |
| Wikipedia | MediaWiki API: search and plain-text extracts |
| arXiv, OpenAlex | APIs: abstracts, authors, dates, citation counts (OpenAlex) |
| Semantic Scholar | optional (`scholar`): its keyless pool is usually rate limited (HTTP 429), so it is off by default |
| your library | PDFs, Markdown and text in `data/library/`, BM25-searched like any source |

**Retrieval**: passages of about 900 characters on sentence boundaries, keeping offsets. BM25 plus fastembed
`bge-small-en-v1.5` (local ONNX, no quota) with exact cosine search, fused with RRF over all of a
sub-question's queries, at most 3 passages per source.

**Source quality** (`sources/quality.py`, shown next to every citation): official/government 0.9, research
institutions 0.85, scholarly 0.8 (by citations), established news 0.75, preprints 0.72, Wikipedia 0.68, unknown
sites 0.55, press releases 0.5, blogs and user content 0.35. Older sources lose 0.05-0.12, and pages with stripped
injection lines lose 0.15. It is a heuristic and the report says so.

## Layout

```
src/ranalyst/
  graph.py         LangGraph workflow (Send fan-out, coverage loop, check/edit loop, checkpoints)
  agents/          planner, researcher (+ claim verification), critic, writer, editor (+ judge)
  coverage.py      the "enough?" decision
  faithfulness.py  sentence scoring
  sources/         web+news (ddgs), wikipedia, scholarly (arXiv, OpenAlex, S2), library, demo, quality
  fetch.py         polite cached fetching, trafilatura, PDFs
  index.py         passages, BM25 + fastembed hybrid with RRF
  report.py        HTML/Markdown with passage-level citations     export.py  PDF, PPTX
  watch.py         follow-a-topic mode and diffs                  evals.py   scorer + end-to-end evals
  service.py, store.py, cli.py, llm.py, text.py, sanitize.py, models.py
  demo/            fictional corpus + gold facts, faithfulness gold set
app/streamlit_app.py
```

MIT licensed. Research output can be wrong: check the cited passages before relying on a finding.
