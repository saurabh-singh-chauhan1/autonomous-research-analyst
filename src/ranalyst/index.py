"""Passages and hybrid retrieval.

Each fetched source is cut into passages of about 900 characters on sentence boundaries. Offsets are kept,
so every claim can point to the exact span of the source it came from.

Retrieval (per sub-question) is hybrid:
- BM25 over the passages (exact terms: "VS-9540", "LFP", "FY2026"),
- dense vectors from fastembed's local ONNX model (bge-small, no API quota), exact cosine search in numpy,
- fused with Reciprocal Rank Fusion over every query of the sub-question,
- then capped at `per_source` passages per source, so one long page cannot crowd out the others.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Passage
from .text import split_sentences, tokenize

log = logging.getLogger(__name__)


def make_passages(source_id: str, text: str, size: int = 900, min_chars: int = 120) -> list[Passage]:
    out: list[Passage] = []
    start = end = None
    for s, e in split_sentences(text):
        if start is None:
            start, end = s, e
            continue
        if e - start > size and end - start >= min_chars:
            out.append(Passage(id=f"{source_id}.p{len(out) + 1}", source_id=source_id, start=start, end=end,
                               text=text[start:end]))
            start = s
        end = e
    if start is not None and end is not None and (end - start >= min_chars or not out):
        if out and end - start < min_chars:  # glue a short tail to the previous passage
            prev = out.pop()
            start = prev.start
        out.append(Passage(id=f"{source_id}.p{len(out) + 1}", source_id=source_id, start=start, end=end,
                           text=text[start:end]))
    return [p for p in out if len(p.text.strip()) >= 40]


class Embedder:
    _lock = threading.Lock()
    _models: dict[str, object] = {}
    _cache: dict[str, np.ndarray] = {}

    def __init__(self, cfg):
        self.name = cfg.embed_model
        self.cache_dir = cfg.models_dir

    def _model(self):
        with self._lock:
            if self.name not in self._models:
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                from fastembed import TextEmbedding

                self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._models[self.name] = TextEmbedding(model_name=self.name, cache_dir=str(self.cache_dir))
            return self._models[self.name]

    def passages(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts) if k not in self._cache]
        if missing:
            vecs = list(self._model().passage_embed([t for _, t in missing]))
            with self._lock:
                for (k, _), v in zip(missing, vecs):
                    self._cache[k] = np.asarray(v, dtype=np.float32)
        return np.stack([self._cache[k] for k in keys]) if keys else np.zeros((0, 384), dtype=np.float32)

    def query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._model().query_embed([text]))), dtype=np.float32)


class PassageIndex:
    def __init__(self, passages: list[Passage], labels: dict[str, str] | None = None, embedder: Embedder | None = None):
        """`labels` maps source id -> a title line that is indexed with each of its passages."""
        self.passages = passages
        self.labels = labels or {}
        self.embedder = embedder
        self._docs = [tokenize(f"{self.labels.get(p.source_id, '')} {p.text}") or ["_"] for p in passages]
        self._bm25 = BM25Okapi(self._docs) if passages else None
        self._vecs: np.ndarray | None = None
        if embedder is not None and passages:
            try:
                v = embedder.passages([f"{self.labels.get(p.source_id, '')}\n{p.text}" for p in passages])
                self._vecs = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
            except Exception as e:  # model download blocked, onnx missing...: BM25 still works
                log.warning("Dense retrieval unavailable (%s); using BM25 only.", e)
                self.embedder = None

    @property
    def dense(self) -> bool:
        return self._vecs is not None

    def _ranked(self, query: str) -> list[list[int]]:
        lists = []
        q = tokenize(query)
        if self._bm25 is not None and q:
            scores = self._bm25.get_scores(q)
            qs = set(q)
            # BM25's idf is unreliable on tiny collections: also require word overlap
            matching = [i for i in range(len(self.passages)) if qs & set(self._docs[i])]
            lists.append(sorted(matching, key=lambda i: (scores[i], len(qs & set(self._docs[i]))), reverse=True)[:40])
        if self._vecs is not None:
            try:
                qv = self.embedder.query(query)
                qv = qv / (np.linalg.norm(qv) + 1e-9)
                sims = self._vecs @ qv
                lists.append([int(i) for i in np.argsort(-sims)[:40]])
            except Exception as e:
                log.warning("Dense query failed (%s)", e)
        return lists

    def search(self, queries: list[str], k: int = 10, per_source: int = 3) -> list[Passage]:
        fused: dict[int, float] = {}
        for q in queries:
            for ranked in self._ranked(q):
                for pos, i in enumerate(ranked):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + pos + 1)
        out, per = [], {}
        for i, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True):
            p = self.passages[i]
            if per.get(p.source_id, 0) >= per_source:
                continue
            per[p.source_id] = per.get(p.source_id, 0) + 1
            out.append(p)
            if len(out) >= k:
                break
        return out
