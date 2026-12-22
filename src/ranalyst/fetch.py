"""Polite page fetching with a disk cache.

- One request per domain per second, a timeout, a 4 MB cap and HTML/PDF/plain text only.
- HTML: trafilatura extracts the main text (no menus, ads or footers) and the publication date.
- PDF: pypdf, page by page, keeping where each page starts so a citation can say "p. 7".
- Every page is cached in data/pages/, so re-running a report (or its weekly follow-up) re-reads nothing
  that it already has. `max_age_days` refreshes the cache for the weekly mode.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone

import requests

from .sources import Page, canonical_url
from .sources.quality import domain_of

log = logging.getLogger(__name__)
MAX_BYTES = 4_000_000


class Fetcher:
    def __init__(self, cfg, session: requests.Session | None = None, max_age_days: float | None = None):
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": cfg.user_agent, "Accept-Language": "en;q=0.9"})
        self.max_age_days = max_age_days
        self._lock = threading.Lock()
        self._next: dict[str, float] = {}

    def _path(self, url: str):
        return self.cfg.pages_dir / f"{hashlib.sha1(canonical_url(url).encode()).hexdigest()[:20]}.json"

    def cached(self, url: str) -> Page | None:
        path = self._path(url)
        if not path.exists():
            return None
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if self.max_age_days is not None:
            fetched = datetime.fromisoformat(d.get("fetched", "2000-01-01T00:00:00+00:00"))
            if datetime.now(timezone.utc) - fetched > timedelta(days=self.max_age_days):
                return None
        if d.get("failed"):
            return None
        return Page(d["url"], d["title"], d["text"], d.get("published", ""), d.get("page_starts", []))

    def _save(self, url: str, page: Page | None, error: str = "") -> None:
        self.cfg.pages_dir.mkdir(parents=True, exist_ok=True)
        d = {"url": url, "fetched": datetime.now(timezone.utc).isoformat()}
        if page is None:
            d.update(failed=True, error=error, title="", text="")
        else:
            d.update(title=page.title, text=page.text, published=page.published, page_starts=page.page_starts)
        self._path(url).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    def _polite(self, url: str) -> None:
        dom = domain_of(url)
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next.get(dom, 0.0))
            self._next[dom] = start + 1.0
        if start > now:
            time.sleep(start - now)

    def get(self, url: str, title: str = "") -> Page | None:
        hit = self.cached(url)
        if hit is not None:
            return hit
        self._polite(url)
        try:
            r = self.session.get(url, timeout=self.cfg.fetch_timeout_s, stream=True, allow_redirects=True)
            if r.status_code >= 400:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            ctype = r.headers.get("content-type", "").lower()
            body = r.raw.read(MAX_BYTES + 1, decode_content=True)
            if len(body) > MAX_BYTES:
                raise ValueError("page larger than 4 MB")
        except Exception as e:  # network errors, timeouts, blocked sites
            log.info("fetch failed %s: %s", url, e)
            self._save(url, None, str(e))
            return None
        try:
            if "pdf" in ctype or url.lower().endswith(".pdf"):
                page = pdf_page(url, title, body)
            elif "html" in ctype or "xml" in ctype or not ctype:
                page = html_page(url, title, body.decode(r.encoding or "utf-8", errors="replace"))
            elif ctype.startswith("text/"):
                page = Page(url, title or url, body.decode(r.encoding or "utf-8", errors="replace"))
            else:
                page = None
        except Exception as e:
            log.info("extract failed %s: %s", url, e)
            page = None
        if page is not None and len(page.text) < 200:
            page = None
        self._save(url, page, "" if page else "no readable text")
        return page


def html_page(url: str, title: str, html: str) -> Page | None:
    import trafilatura

    raw = trafilatura.extract(html, url=url, output_format="json", with_metadata=True, include_comments=False,
                              include_tables=True, favor_precision=True)
    if not raw:
        return None
    d = json.loads(raw)
    text = d.get("text") or d.get("raw_text") or ""
    return Page(url, d.get("title") or title or url, text, d.get("date") or "")


def pdf_page(url: str, title: str, data: bytes, max_pages: int = 60) -> Page | None:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts, starts, pos = [], [], 0
    for page in reader.pages[:max_pages]:
        t = (page.extract_text() or "").strip()
        starts.append(pos)
        parts.append(t)
        pos += len(t) + 2
    text = "\n\n".join(parts)
    meta_title = ""
    try:
        meta_title = (reader.metadata.title or "") if reader.metadata else ""
    except Exception:
        pass
    return Page(url, title or meta_title or url.rsplit("/", 1)[-1], text, "", starts)
