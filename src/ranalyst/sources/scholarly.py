"""Scholarly sources, free and keyless: arXiv (preprints), OpenAlex (250M+ works) and Semantic Scholar.

They return titles, authors, years, citation counts and abstracts. Abstracts are what gets cited (full PDFs
are out of scope for a free-tier budget); the citation links to the paper page.
Semantic Scholar's keyless pool is often rate limited (HTTP 429): it backs off once, then returns nothing,
and OpenAlex covers the same ground.
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET

import requests

from . import Hit, Page

log = logging.getLogger(__name__)


class _Api:
    kind = ""

    def __init__(self, cfg, session: requests.Session | None = None):
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": cfg.user_agent})

    def fetch(self, hit: Hit) -> Page | None:
        if len(hit.text) < 150:
            return None
        head = f"{hit.title}\n\n"
        meta = ", ".join(x for x in [", ".join(hit.authors[:4]) + (" et al." if len(hit.authors) > 4 else ""),
                                     hit.published[:4]] if x)
        return Page(hit.url, hit.title, head + (f"{meta}\n\n" if meta else "") + hit.text, hit.published)


class ArxivSource(_Api):
    kind = "arxiv"
    NS = {"a": "http://www.w3.org/2005/Atom"}

    def search(self, query: str, k: int) -> list[Hit]:
        try:
            r = self.session.get("https://export.arxiv.org/api/query",
                                 params={"search_query": f"all:{query}", "max_results": k, "sortBy": "relevance"},
                                 timeout=self.cfg.fetch_timeout_s + 10)
            r.raise_for_status()
            root = ET.fromstring(r.text)
        except Exception as e:
            log.info("arxiv search failed: %s", e)
            return []
        out = []
        for i, e in enumerate(root.findall("a:entry", self.NS)):
            def t(tag: str) -> str:
                el = e.find(tag, self.NS)
                return " ".join((el.text or "").split()) if el is not None else ""

            url = t("a:id").replace("http://", "https://")
            authors = [" ".join((a.findtext("a:name", "", self.NS) or "").split()) for a in e.findall("a:author", self.NS)]
            out.append(Hit(url, t("a:title"), t("a:summary")[:300], "arxiv", published=t("a:published")[:10],
                           authors=authors, text=t("a:summary"), rank=i))
        return out


def _abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    words: dict[int, str] = {}
    for w, positions in inv.items():
        for p in positions:
            words[p] = w
    return " ".join(words[i] for i in sorted(words))


class OpenAlexSource(_Api):
    kind = "openalex"

    def search(self, query: str, k: int) -> list[Hit]:
        try:
            r = self.session.get("https://api.openalex.org/works", params={
                "search": query, "per_page": k + 3, "filter": "has_abstract:true",
                "select": "id,doi,title,publication_year,publication_date,cited_by_count,authorships,"
                          "abstract_inverted_index,primary_location"}, timeout=self.cfg.fetch_timeout_s + 10)
            r.raise_for_status()
            rows = r.json().get("results", [])
        except Exception as e:
            log.info("openalex search failed: %s", e)
            return []
        out = []
        for i, w in enumerate(rows):
            abstract = _abstract(w.get("abstract_inverted_index"))
            if len(abstract) < 150:
                continue
            loc = w.get("primary_location") or {}
            url = w.get("doi") or loc.get("landing_page_url") or w.get("id")
            authors = [(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []]
            out.append(Hit(url, w.get("title") or "", abstract[:300], "openalex",
                           published=w.get("publication_date") or str(w.get("publication_year") or ""),
                           authors=[a for a in authors if a], citations=w.get("cited_by_count"), text=abstract,
                           rank=i))
        return out[:k]


class SemanticScholarSource(_Api):
    kind = "scholar"

    def search(self, query: str, k: int) -> list[Hit]:
        params = {"query": query, "limit": k + 2,
                  "fields": "title,abstract,year,url,citationCount,authors,externalIds,publicationDate"}
        rows = []
        for attempt in range(2):
            try:
                r = self.session.get("https://api.semanticscholar.org/graph/v1/paper/search", params=params,
                                     timeout=self.cfg.fetch_timeout_s + 10)
                if r.status_code == 429 and attempt == 0:
                    time.sleep(3)
                    continue
                r.raise_for_status()
                rows = r.json().get("data", [])
                break
            except Exception as e:
                log.info("semantic scholar search failed: %s", e)
                return []
        out = []
        for i, p in enumerate(rows):
            if not p.get("abstract"):
                continue
            doi = (p.get("externalIds") or {}).get("DOI")
            out.append(Hit(f"https://doi.org/{doi}" if doi else p.get("url", ""), p.get("title") or "",
                           p["abstract"][:300], "scholar", published=p.get("publicationDate") or str(p.get("year") or ""),
                           authors=[a.get("name", "") for a in p.get("authors") or []],
                           citations=p.get("citationCount"), text=p["abstract"], rank=i))
        return out[:k]
