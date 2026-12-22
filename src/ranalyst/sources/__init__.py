"""Free research sources, all without API keys.

Each connector has `search(query, k) -> list[Hit]` and `fetch(hit) -> Page | None`. API sources (Wikipedia,
arXiv, OpenAlex, Semantic Scholar) return the text with the hit or in one cheap call; web and news results are
fetched and their main text extracted with trafilatura (fetch.py, cached on disk).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlparse, urlunparse


@dataclass
class Hit:
    url: str
    title: str
    snippet: str
    kind: str
    published: str = ""
    authors: list[str] = field(default_factory=list)
    citations: int | None = None
    text: str = ""                 # filled in by API sources that return the content with the hit
    page_starts: list[int] = field(default_factory=list)
    rank: int = 0


@dataclass
class Page:
    url: str
    title: str
    text: str
    published: str = ""
    page_starts: list[int] = field(default_factory=list)


class Connector(Protocol):
    kind: str

    def search(self, query: str, k: int) -> list[Hit]: ...

    def fetch(self, hit: Hit) -> Page | None: ...


class SourceError(RuntimeError):
    pass


_TRACKING = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|ref_src|cmpid|ocid)")


def canonical_url(url: str) -> str:
    """Same page, same key: drops tracking parameters, fragments, 'www.' and trailing slashes."""
    p = urlparse(url.strip())
    host = (p.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    if host.endswith("m.wikipedia.org"):
        host = host.replace(".m.wikipedia.org", ".wikipedia.org")
    query = "&".join(q for q in p.query.split("&") if q and not _TRACKING.match(q.split("=")[0].lower()))
    path = p.path.rstrip("/") or "/"
    return urlunparse(("https" if p.scheme in ("http", "https") else p.scheme, host, path, "", query, ""))


def source_id(url: str) -> str:
    return "s" + hashlib.sha1(canonical_url(url).encode()).hexdigest()[:5]


def make_connectors(cfg, demo: bool = False, max_age_days: float | None = None) -> dict[str, Connector]:
    """Connectors for the enabled source kinds. `demo` routes every kind to the offline fictional corpus.
    `max_age_days` re-fetches cached pages older than that (the weekly mode)."""
    from .library import LibrarySource

    if demo:
        from .demo import DemoCorpus

        corpus = DemoCorpus()
        return {k: corpus.for_kind(k) for k in ("web", "news", "wikipedia", "arxiv", "openalex", "library")}
    from ..fetch import Fetcher
    from .scholarly import ArxivSource, OpenAlexSource, SemanticScholarSource
    from .web import NewsSource, WebSource
    from .wikipedia import WikipediaSource

    fetcher = Fetcher(cfg, max_age_days=max_age_days)
    available = {
        "web": lambda: WebSource(fetcher),
        "news": lambda: NewsSource(fetcher),
        "wikipedia": lambda: WikipediaSource(cfg),
        "arxiv": lambda: ArxivSource(cfg),
        "openalex": lambda: OpenAlexSource(cfg),
        "scholar": lambda: SemanticScholarSource(cfg),
        "library": lambda: LibrarySource(cfg),
    }
    return {k: available[k]() for k in cfg.sources if k in available}
