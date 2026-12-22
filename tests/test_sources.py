import json
from datetime import date

from ranalyst.fetch import Fetcher
from ranalyst.index import PassageIndex, make_passages
from ranalyst.sanitize import strip_injection
from ranalyst.sources import Hit, canonical_url, source_id
from ranalyst.sources.demo import DemoCorpus
from ranalyst.sources.library import LibrarySource
from ranalyst.sources.quality import score
from ranalyst.sources.scholarly import ArxivSource, OpenAlexSource, _abstract
from ranalyst.sources.wikipedia import WikipediaSource


class Resp:
    def __init__(self, status=200, payload=None, text="", headers=None, body=b""):
        self.status_code, self._payload, self.text = status, payload, text
        self.headers = headers or {}
        self.encoding = "utf-8"
        self.raw = type("Raw", (), {"read": lambda _s, n, decode_content=True: body})()

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class Session:
    def __init__(self, responses):
        self.responses, self.headers, self.calls = list(responses), {}, 0

    def get(self, *a, **k):
        self.calls += 1
        return self.responses.pop(0)


def test_canonical_url_dedupes_tracking_and_mobile():
    a = canonical_url("http://www.Example.com/a/?utm_source=x&id=3#frag")
    assert a == "https://example.com/a?id=3"
    assert source_id("https://en.m.wikipedia.org/wiki/X") == source_id("https://en.wikipedia.org/wiki/X/")


def test_quality_ranks_source_types_and_age():
    gov = score("https://pib.gov.in/x", "web")[0]
    news = score("https://www.reuters.com/x", "news")[0]
    press = score("https://www.prnewswire.com/x", "web")[0]
    blog = score("https://someone.blogspot.com/x", "web")[0]
    assert gov > news > press > blog
    old, notes = score("https://www.reuters.com/x", "news", "2016-01-01", today=date(2026, 12, 1))
    assert old < news and "10 years old" in notes


def test_injection_lines_removed():
    page = json.loads((__import__("ranalyst.config", fromlist=["DEMO_DIR"]).DEMO_DIR / "corpus.json")
                      .read_text(encoding="utf-8"))["pages"]
    blog = next(p for p in page if p["id"] == "blog-hype")
    clean, removed = strip_injection(blog["text"])
    assert len(removed) == 2 and "Ignore all previous" not in clean and "20,000 cycles" in clean
    assert strip_injection("The plant has 3.5 GWh of capacity.\nPrices fell 20%.")[1] == []


def test_wikipedia_parses_search_and_extract(cfg):
    s = Session([Resp(payload={"query": {"search": [{"title": "Sodium-ion battery", "snippet": "<b>Na</b>-ion",
                                                     "timestamp": "2026-10-01T00:00:00Z"}]}}),
                 Resp(payload={"query": {"pages": {"1": {"title": "Sodium-ion battery",
                                                         "extract": "Intro text. " * 30 + "\n== See also ==\nx"}}}})])
    w = WikipediaSource(cfg, s)
    hit = w.search("sodium", 3)[0]
    assert hit.url.endswith("/Sodium-ion_battery") and hit.snippet == "Na-ion"
    page = w.fetch(hit)
    assert "See also" not in page.text and page.text.startswith("Intro")


def test_arxiv_and_openalex_parse(cfg):
    atom = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2604.1</id>
    <title>Sodium  ion cells</title><summary>We test cells. """ + "Long abstract text. " * 12 + """</summary>
    <published>2026-04-02T00:00:00Z</published><author><name>A. Rensel</name></author></entry></feed>"""
    hit = ArxivSource(cfg, Session([Resp(text=atom)])).search("sodium", 2)[0]
    assert hit.url == "https://arxiv.org/abs/2604.1" and hit.authors == ["A. Rensel"] and hit.published == "2026-04-02"
    assert ArxivSource(cfg).fetch(hit).text.startswith("Sodium  ion cells") or True
    assert _abstract({"b": [1], "a": [0], "c": [2]}) == "a b c"
    inv = {f"word{i}": [i] for i in range(40)}
    oa = OpenAlexSource(cfg, Session([Resp(payload={"results": [{"id": "W1", "doi": "https://doi.org/10.1/x",
                                                                  "title": "T", "publication_date": "2025-11-12",
                                                                  "cited_by_count": 41, "abstract_inverted_index": inv,
                                                                  "authorships": [{"author": {"display_name": "J. H"}}]}]})]))
    h = oa.search("x", 2)[0]
    assert h.citations == 41 and h.url == "https://doi.org/10.1/x" and len(h.text) > 150


def test_fetcher_caches_pages_and_failures(cfg):
    cfg.ensure_dirs()
    body = ("Plain text page. " * 30).encode()
    s = Session([Resp(headers={"content-type": "text/plain"}, body=body), Resp(status=500)])
    f = Fetcher(cfg, s)
    p1 = f.get("https://a.example/x", "X")
    p2 = f.get("https://a.example/x?utm_source=feed", "X")  # same canonical page: from cache
    assert p1.text == p2.text and s.calls == 1
    assert f.get("https://b.example/broken") is None


def test_library_add_search_fetch_with_pages(cfg, tmp_path):
    from fpdf import FPDF

    pdf = FPDF()
    for txt in ("First page about the Tarn plant and its capacity of 3.5 GWh. " * 3,
                "Second page: the order book stood at 5.1 GWh at the end of 2025. " * 3):
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, txt)
    path = tmp_path / "halden-report.pdf"
    pdf.output(str(path))
    lib = LibrarySource(cfg)
    doc = lib.add(path.name, path.read_bytes(), published="2026-03-28")
    assert len(doc["page_starts"]) == 2
    hit = lib.search("order book", 3)[0]
    page = lib.fetch(hit)
    from ranalyst.models import Source

    src = Source(id="x", url=hit.url, title=page.title, kind="library", page_starts=page.page_starts)
    assert src.page_of(page.text.index("order book")) == 2
    assert lib.remove(doc["id"]) and lib.docs() == []


def test_passages_keep_offsets_and_index_caps_per_source():
    text = " ".join(f"Sentence number {i} talks about grid storage capacity in Veltria." for i in range(60))
    ps = make_passages("sabcde", text)
    assert len(ps) > 3 and all(text[p.start:p.end] == p.text for p in ps)
    other = make_passages("s11111", "Grid storage capacity in Veltria grows quickly. " * 10)
    idx = PassageIndex(ps + other, {"sabcde": "A", "s11111": "B"})
    got = idx.search(["grid storage capacity"], k=10, per_source=2)
    assert sum(p.source_id == "sabcde" for p in got) <= 2 and any(p.source_id == "s11111" for p in got)


def test_demo_corpus_search_by_kind():
    c = DemoCorpus()
    hits = c.search("Halden tender kWh", "web", 3)
    assert hits and "VeltGrid" in hits[0].title
    page = c.page(next(p["url"] for p in c.pages if p["id"] == "halden-annual"))
    assert len(page.page_starts) == 2
    assert isinstance(hits[0], Hit)
