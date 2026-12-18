"""Okapi BM25, the classic lexical ranking function.

For a query Q and a document D:

    score(D, Q) = sum over terms t in Q of
                  idf(t) * tf(t, D) * (k1 + 1) / (tf(t, D) + k1 * (1 - b + b * |D| / avgdl))

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

- tf saturates: the 10th occurrence of a word adds much less than the 1st (k1 controls how fast).
- long documents are penalised, because they contain more words by chance (b controls how much).
- rare terms count more than common ones (idf).

The index is an inverted index: term -> list of (document, term frequency),
so a query only touches the documents that contain at least one query term.
"""

import math
from collections import Counter, defaultdict

import numpy as np


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}
        self.doc_len = np.zeros(0)
        self.avgdl = 0.0
        self.n_docs = 0

    def fit(self, corpus_tokens: list[list[str]]) -> "BM25":
        postings = defaultdict(list)
        for i, tokens in enumerate(corpus_tokens):
            for term, tf in Counter(tokens).items():
                postings[term].append((i, tf))
        self.postings = dict(postings)
        self.n_docs = len(corpus_tokens)
        self.doc_len = np.array([len(t) for t in corpus_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.idf = {
            term: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }
        return self

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs)
        if self.n_docs == 0:
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term in set(query_tokens):
            if term not in self.postings:
                continue
            idx, tf = zip(*self.postings[term])
            idx = np.fromiter(idx, dtype=np.int64)
            tf = np.fromiter(tf, dtype=np.float64)
            scores[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return scores

    def top_k(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        scores = self.scores(query_tokens)
        k = min(k, self.n_docs)
        if k == 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]
