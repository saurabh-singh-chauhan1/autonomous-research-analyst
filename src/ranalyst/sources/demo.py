"""The offline demo corpus: a fictional country (Veltria) and three fictional battery makers.

13 pages of different kinds (official, tender results, news, press release, encyclopedia, preprint, scholarly,
a low-quality blog with a prompt injection, an outdated article and an uploaded annual report), with a planted
conflict. Used by `analyst research --demo`, the tests and `analyst eval`. Nothing here touches the network.
"""

from __future__ import annotations

import json
from functools import cached_property

from rank_bm25 import BM25Okapi

from ..config import DEMO_DIR
from ..text import tokenize
from . import Hit, Page


def load_corpus() -> dict:
    return json.loads((DEMO_DIR / "corpus.json").read_text(encoding="utf-8"))


class DemoCorpus:
    def __init__(self, data: dict | None = None):
        self.data = data or load_corpus()
        self.pages = self.data["pages"]
        self.by_url = {p["url"]: p for p in self.pages}

    @cached_property
    def question(self) -> str:
        return self.data["question"]

    def for_kind(self, kind: str) -> "DemoSource":
        return DemoSource(self, kind)

    def search(self, query: str, kind: str, k: int) -> list[Hit]:
        pages = [p for p in self.pages if p["kind"] == kind]
        if not pages:
            return []
        docs = [tokenize(p["title"] + " " + p["text"]) for p in pages]
        q = tokenize(query)
        scores = BM25Okapi(docs).get_scores(q)
        ranked = sorted((i for i in range(len(pages)) if set(q) & set(docs[i])), key=lambda i: scores[i], reverse=True)
        return [Hit(pages[i]["url"], pages[i]["title"], pages[i]["text"][:300], kind,
                    published=pages[i].get("published", ""), citations=pages[i].get("citations"), rank=r)
                for r, i in enumerate(ranked[:k])]

    def page(self, url: str) -> Page | None:
        p = self.by_url.get(url)
        if p is None:
            return None
        starts = [0] + [p["text"].find(m) for m in p.get("page_markers", []) if p["text"].find(m) > 0]
        return Page(p["url"], p["title"], p["text"], p.get("published", ""), starts if len(starts) > 1 else [])


class DemoSource:
    def __init__(self, corpus: DemoCorpus, kind: str):
        self.corpus, self.kind = corpus, kind

    def search(self, query: str, k: int) -> list[Hit]:
        return self.corpus.search(query, self.kind, k)

    def fetch(self, hit: Hit) -> Page | None:
        return self.corpus.page(hit.url)
