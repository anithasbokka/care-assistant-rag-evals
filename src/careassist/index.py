"""Hybrid retrieval: BM25 and dense cosine similarity fused by reciprocal rank.

Care questions mix exact tokens (plan names, fee amounts, form numbers) with
loosely worded intent. BM25 handles the first, embeddings the second, and
reciprocal rank fusion combines them without having to calibrate two
incomparable score scales.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder
from .text import tokenize

Mode = Literal["hybrid", "dense", "bm25"]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


class BM25:
    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(doc) for doc in documents]
        self.lengths = np.array([len(doc) for doc in documents], dtype=np.float64)
        self.avg_length = float(self.lengths.mean()) if len(documents) else 0.0
        doc_freq: Counter[str] = Counter()
        for freqs in self.term_freqs:
            doc_freq.update(freqs.keys())
        n = len(documents)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}

    def scores(self, query: Sequence[str]) -> np.ndarray:
        out = np.zeros(len(self.term_freqs))
        for i, freqs in enumerate(self.term_freqs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_length or 1.0))
            for term in set(query):
                tf = freqs.get(term, 0)
                if tf:
                    out[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out


def _ranking(scores: np.ndarray) -> list[int]:
    """Indices by descending score; ties broken by position so results are deterministic."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


class HybridIndex:
    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, rrf_k: int = 60):
        if not chunks:
            raise ValueError("cannot build an index over zero chunks")
        self.chunks = list(chunks)
        self.embedder = embedder
        self.rrf_k = rrf_k
        texts = [c.indexed_text for c in self.chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.vectors = embedder.embed(texts)

    def search(self, query: str, k: int = 3, mode: Mode = "hybrid") -> list[Hit]:
        bm25_scores = self.bm25.scores(tokenize(query))
        dense_scores = self.vectors @ self.embedder.embed([query])[0]

        if mode == "bm25":
            final = bm25_scores
        elif mode == "dense":
            final = dense_scores
        elif mode == "hybrid":
            final = np.zeros(len(self.chunks))
            for scores in (bm25_scores, dense_scores):
                for rank, index in enumerate(_ranking(scores), start=1):
                    final[index] += 1.0 / (self.rrf_k + rank)
        else:
            raise ValueError(f"unknown retrieval mode: {mode}")

        order = _ranking(final)[:k]
        return [Hit(self.chunks[i], float(final[i]), rank) for rank, i in enumerate(order, start=1)]
