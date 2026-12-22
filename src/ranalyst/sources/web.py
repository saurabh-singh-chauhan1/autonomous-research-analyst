"""Web and news search through the `ddgs` metasearch package (DuckDuckGo and friends, no key).

Free metasearch is flaky: one backend can return nothing for a while. The search tries several backends
in turn and remembers which one worked last.
"""

from __future__ import annotations

import logging
import threading
import time

from . import Hit, Page

log = logging.getLogger(__name__)

BACKENDS = ("auto", "bing", "yahoo", "duckduckgo", "brave", "mojeek")
SKIP_DOMAINS = ("youtube.com", "facebook.com", "instagram.com", "tiktok.com", "pinterest.com", "x.com",
                "twitter.com", "linkedin.com/posts")


class _Ddgs:
    _lock = threading.Lock()
    _last_good = "auto"

    def __init__(self, fetcher):
        self.fetcher = fetcher

    def _call(self, method: str, query: str, k: int) -> list[dict]:
        from ddgs import DDGS

        order = [self._last_good] + [b for b in BACKENDS if b != self._last_good]
        for i, backend in enumerate(order):
            try:
                with self._lock:  # ddgs is not thread-safe; searches are cheap next to page fetches
                    rows = getattr(DDGS(timeout=15), method)(query, max_results=k, backend=backend)
                if rows:
                    _Ddgs._last_good = backend
                    return rows
            except Exception as e:
                log.info("ddgs %s/%s failed: %s", method, backend, str(e)[:120])
            if i < len(order) - 1:
                time.sleep(0.6)
        return []

    def fetch(self, hit: Hit) -> Page | None:
        page = self.fetcher.get(hit.url, hit.title)
        if page is not None and hit.published and not page.published:
            page.published = hit.published
        return page


class WebSource(_Ddgs):
    kind = "web"

    def search(self, query: str, k: int) -> list[Hit]:
        out = []
        for i, r in enumerate(self._call("text", query, k + 2)):
            url = r.get("href") or r.get("url") or ""
            if not url.startswith("http") or any(d in url for d in SKIP_DOMAINS):
                continue
            out.append(Hit(url, r.get("title", ""), r.get("body", ""), "web", rank=i))
        return out[:k]


class NewsSource(_Ddgs):
    kind = "news"

    def search(self, query: str, k: int) -> list[Hit]:
        out = []
        for i, r in enumerate(self._call("news", query, k)):
            url = r.get("url") or r.get("href") or ""
            if url.startswith("http"):
                out.append(Hit(url, r.get("title", ""), r.get("body", ""), "news",
                               published=(r.get("date") or "")[:10], rank=i))
        return out[:k]
