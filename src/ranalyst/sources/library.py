"""Your own documents (PDF, Markdown, text): `analyst ingest report.pdf`.

They are stored in data/library/ with page offsets, searched with BM25 like any other source, and cited by
file name and page ("annual-report.pdf, p. 12").
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path

from rank_bm25 import BM25Okapi

from ..text import tokenize
from . import Hit, Page


class LibrarySource:
    kind = "library"

    def __init__(self, cfg):
        self.dir = cfg.data_dir / "library"

    def docs(self) -> list[dict]:
        if not self.dir.exists():
            return []
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return out

    def add(self, name: str, data: bytes, title: str = "", published: str = "") -> dict:
        from ..fetch import pdf_page
        from ..sanitize import strip_injection

        sha = hashlib.sha256(data).hexdigest()[:16]
        if name.lower().endswith(".pdf"):
            page = pdf_page(f"library://{sha}/{name}", title or Path(name).stem, data, max_pages=400)
            text, starts = page.text, page.page_starts
        else:
            text, starts = data.decode("utf-8", errors="replace"), []
        if len(text.strip()) < 100:
            raise ValueError(f"{name}: no readable text (scanned PDFs need OCR first).")
        _, removed = strip_injection(text)
        doc = {"id": sha, "name": name, "title": title or Path(name).stem.replace("-", " ").replace("_", " "),
               "text": text, "page_starts": starts, "added": date.today().isoformat(), "published": published,
               "suspicious_lines": len(removed)}
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{sha}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        return doc

    def remove(self, doc_id: str) -> bool:
        p = self.dir / f"{doc_id}.json"
        if p.exists():
            p.unlink()
            return True
        return False

    def search(self, query: str, k: int) -> list[Hit]:
        docs = self.docs()
        if not docs:
            return []
        paras, owner = [], []
        for i, d in enumerate(docs):
            for para in re.split(r"\n\s*\n", d["text"]):
                if len(para) > 80:
                    paras.append(tokenize(para) or ["_"])
                    owner.append((i, para))
        if not paras:
            return []
        q = tokenize(query)
        scores = BM25Okapi(paras).get_scores(q)
        best: dict[int, tuple[float, str]] = {}
        for (i, para), s, toks in zip(owner, scores, paras):
            if set(q) & set(toks) and s > best.get(i, (-1e9, ""))[0]:
                best[i] = (s, para)
        ranked = sorted(best.items(), key=lambda x: x[1][0], reverse=True)[:k]
        return [Hit(f"library://{docs[i]['id']}/{docs[i]['name']}", docs[i]["title"], para[:300], "library",
                    published=docs[i].get("published", ""), rank=r) for r, (i, (_, para)) in enumerate(ranked)]

    def fetch(self, hit: Hit) -> Page | None:
        doc_id = hit.url.split("//", 1)[1].split("/", 1)[0]
        p = self.dir / f"{doc_id}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return Page(hit.url, d["title"], d["text"], d.get("published", ""), d.get("page_starts", []))
