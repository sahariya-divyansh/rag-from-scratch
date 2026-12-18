"""Retrievers: lexical (BM25), dense (embeddings) and hybrid (both, fused).

Lexical and dense search fail in different ways. BM25 is excellent at exact
names, numbers and rare terms, and useless when the question uses different
words than the document. Dense search handles paraphrases but can miss an
exact identifier. Hybrid retrieval runs both and merges the rankings with
Reciprocal Rank Fusion:

    rrf(d) = sum over retrievers r of 1 / (k + rank_r(d))

RRF only looks at ranks, so it does not care that BM25 scores and cosine
similarities live on completely different scales. k = 60 is the value from the
original paper (Cormack et al., 2009) and works well almost everywhere.
"""

from dataclasses import dataclass

from .bm25 import BM25
from .chunking import Chunk
from .text import tokenize
from .vectorstore import VectorStore


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int
    retriever: str


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.bm25 = BM25(k1, b).fit([tokenize(c.indexed_text()) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        ranked = self.bm25.top_k(tokenize(query), k)
        return [Hit(self.chunks[i], s, r + 1, self.name) for r, (i, s) in enumerate(ranked)]


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: list[Chunk], embedder, vectors=None):
        self.chunks = chunks
        self.embedder = embedder
        self.store = VectorStore()
        if vectors is None:
            vectors = embedder.embed([c.indexed_text() for c in chunks])
        self.store.add(vectors)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.embedder.embed([query])[0]
        ranked = self.store.search(q, k)
        return [Hit(self.chunks[i], s, r + 1, self.name) for r, (i, s) in enumerate(ranked)]


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60, weights=None) -> list[tuple[str, float, Hit]]:
    """Merge several ranked lists. Returns (chunk_id, fused_score, hit) sorted by score."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for w, ranking in zip(weights, rankings):
        for hit in ranking:
            cid = hit.chunk.id
            fused[cid] = fused.get(cid, 0.0) + w / (k + hit.rank)
            best.setdefault(cid, hit)
    order = sorted(fused, key=lambda c: -fused[c])
    return [(c, fused[c], best[c]) for c in order]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers, rrf_k: int = 60, candidates: int = 20, weights=None):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidates = candidates  # how deep to read each list before fusing
        self.weights = weights

    def search(self, query: str, k: int = 5) -> list[Hit]:
        rankings = [r.search(query, max(k, self.candidates)) for r in self.retrievers]
        fused = reciprocal_rank_fusion(rankings, self.rrf_k, self.weights)[:k]
        return [Hit(hit.chunk, score, r + 1, self.name) for r, (_, score, hit) in enumerate(fused)]
