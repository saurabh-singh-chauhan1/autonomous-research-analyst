"""Wikipedia through its public API: search, then the plain-text article (no HTML scraping)."""

from __future__ import annotations

import logging
import re

import requests

from . import Hit, Page

log = logging.getLogger(__name__)
API = "https://en.wikipedia.org/w/api.php"
MAX_CHARS = 60_000


class WikipediaSource:
    kind = "wikipedia"

    def __init__(self, cfg, session: requests.Session | None = None):
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": cfg.user_agent})

    def search(self, query: str, k: int) -> list[Hit]:
        try:
            r = self.session.get(API, params={"action": "query", "list": "search", "srsearch": query,
                                              "srlimit": k, "format": "json", "srprop": "snippet|timestamp"},
                                 timeout=self.cfg.fetch_timeout_s)
            r.raise_for_status()
            rows = r.json().get("query", {}).get("search", [])
        except Exception as e:
            log.info("wikipedia search failed: %s", e)
            return []
        out = []
        for i, row in enumerate(rows):
            title = row["title"]
            snippet = re.sub(r"<[^>]+>", "", row.get("snippet", ""))
            out.append(Hit(f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}", title, snippet, "wikipedia",
                           published=(row.get("timestamp") or "")[:10], rank=i))
        return out

    def fetch(self, hit: Hit) -> Page | None:
        try:
            r = self.session.get(API, params={"action": "query", "prop": "extracts", "explaintext": 1,
                                              "titles": hit.title, "format": "json", "redirects": 1},
                                 timeout=self.cfg.fetch_timeout_s)
            r.raise_for_status()
            pages = r.json().get("query", {}).get("pages", {})
        except Exception as e:
            log.info("wikipedia fetch failed: %s", e)
            return None
        for p in pages.values():
            text = p.get("extract") or ""
            # drop the reference-only tail sections
            text = re.split(r"\n==\s*(References|External links|See also|Further reading|Notes)\s*==", text)[0]
            text = re.sub(r"\n(=+)\s*(.+?)\s*\1\n", lambda m: f"\n\n{m.group(2)}\n", text)
            if len(text) > 200:
                return Page(hit.url, p.get("title", hit.title), text[:MAX_CHARS], hit.published)
        return None
