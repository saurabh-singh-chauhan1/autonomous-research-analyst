"""How much to trust a source, from what it is (not from what it says). Shown next to every citation.

The score (0-1) ranks search results before fetching, tells the critic which side of a conflict is better
supported, and is reported so a reader can judge for themselves. It is a heuristic, and says so in its notes.
"""

from __future__ import annotations

import re
from datetime import date
from urllib.parse import urlparse

OFFICIAL = re.compile(r"(\.gov(\.[a-z]{2})?|\.gouv\.fr|\.nic\.in|\.gc\.ca|\.europa\.eu|\.int|\.mil)$")
ACADEMIC = re.compile(r"(\.edu|\.ac\.[a-z]{2}|\.edu\.[a-z]{2})$")
INSTITUTIONS = {"who.int", "oecd.org", "iea.org", "worldbank.org", "imf.org", "un.org", "irena.org", "nrel.gov",
                "rbi.org.in", "sebi.gov.in", "pib.gov.in", "niti.gov.in", "nature.com", "science.org", "sciencedirect.com",
                "springer.com", "wiley.com", "ieee.org", "acm.org", "nih.gov", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
                "arxiv.org", "openalex.org", "semanticscholar.org", "doi.org", "statista.com", "ourworldindata.org"}
MAJOR_NEWS = {"reuters.com", "bloomberg.com", "ft.com", "wsj.com", "economist.com", "nytimes.com", "bbc.com",
              "bbc.co.uk", "theguardian.com", "apnews.com", "economictimes.indiatimes.com", "livemint.com",
              "thehindu.com", "business-standard.com", "thehindubusinessline.com", "moneycontrol.com", "cnbc.com",
              "financialexpress.com", "indianexpress.com", "hindustantimes.com", "techcrunch.com", "theverge.com",
              "arstechnica.com", "wired.com", "forbes.com", "axios.com", "nikkei.com", "scmp.com",
              "veltria-herald.example"}
PRESS_WIRES = {"prnewswire.com", "businesswire.com", "globenewswire.com", "einpresswire.com", "accesswire.com",
               "newswire.com"}
USER_CONTENT = {"medium.com", "quora.com", "reddit.com", "substack.com", "blogspot.com", "wordpress.com",
                "linkedin.com", "facebook.com", "x.com", "twitter.com", "youtube.com", "tumblr.com", "tiktok.com",
                "instagram.com", "pinterest.com"}
SEO_HINTS = re.compile(r"(top-?\d+|best-|review|vs-|-vs|coupon|deal)", re.I)


def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _matches(domain: str, names: set[str]) -> bool:
    return any(domain == n or domain.endswith("." + n) for n in names)


def score(url: str, kind: str, published: str = "", citations: int | None = None,
          today: date | None = None) -> tuple[float, list[str]]:
    d = domain_of(url)
    notes: list[str] = []
    if kind == "library":
        s, notes = 0.8, ["your uploaded document"]
    elif kind in ("openalex", "scholar"):
        s, notes = 0.8, ["scholarly record (abstract)"]
        if citations is not None:
            if citations >= 100:
                s, notes = 0.9, [f"scholarly, {citations} citations"]
            elif citations < 3:
                s, notes = 0.72, [f"scholarly, {citations} citations"]
            else:
                notes = [f"scholarly, {citations} citations"]
    elif kind == "arxiv" or d.endswith("arxiv.org"):
        s, notes = 0.72, ["preprint (not peer reviewed)"]
    elif kind == "wikipedia" or d.endswith("wikipedia.org"):
        s, notes = 0.68, ["encyclopedia (check its references)"]
    elif OFFICIAL.search(d) or d.endswith(".gov.example"):
        s, notes = 0.9, ["official / government"]
    elif _matches(d, INSTITUTIONS):
        s, notes = 0.85, ["research institution or publisher"]
    elif ACADEMIC.search(d):
        s, notes = 0.8, ["academic"]
    elif _matches(d, MAJOR_NEWS):
        s, notes = 0.75, ["established news outlet"]
    elif _matches(d, PRESS_WIRES) or "/press" in url or "press-release" in url or "/newsroom" in url:
        s, notes = 0.5, ["press release (self-reported)"]
    elif _matches(d, USER_CONTENT) or "blog" in d:
        s, notes = 0.35, ["user-generated or blog"]
    else:
        s, notes = 0.55, ["unknown site"]
        if SEO_HINTS.search(urlparse(url).path or ""):
            s, notes = 0.45, ["unknown site, listicle/SEO-style URL"]
    year = _year(published)
    if year:
        age = (today or date.today()).year - year
        if age >= 6:
            s -= 0.12
            notes.append(f"{age} years old")
        elif age >= 3:
            s -= 0.05
            notes.append(f"{age} years old")
    return round(max(0.05, min(1.0, s)), 2), notes


def _year(published: str) -> int | None:
    m = re.search(r"(19|20)\d{2}", published or "")
    return int(m.group()) if m else None
