"""Turning text into vectors.

Two embedders are included:

LSAEmbedder (default, no downloads, no API)
    Latent Semantic Analysis written with numpy. Build a TF-IDF matrix of
    chunks x terms, factor it with a singular value decomposition, and keep the
    top r directions. Words that appear in similar contexts end up pointing in
    similar directions, so a query can match a chunk that shares few exact
    words with it. It is far weaker than a neural embedding model, but it is
    fully transparent and shows the idea behind dense retrieval.

APIEmbedder
    Calls any OpenAI-compatible /embeddings endpoint: Ollama
    (nomic-embed-text), LM Studio, vLLM, OpenAI, and others.

Every embedder returns L2-normalised float32 vectors, so cosine similarity is
just a dot product.
"""

import math
import os
from collections import Counter

import numpy as np

from .http import post_json
from .text import tokenize


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class LSAEmbedder:
    name = "lsa"

    def __init__(self, dim: int = 128, min_df: int = 1, keep: float = 0.5):
        self.dim = dim
        self.min_df = min_df
        self.keep = keep  # fraction of the matrix rank to keep (capped at dim)
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0, dtype=np.float32)
        self.components = np.zeros((0, 0), dtype=np.float32)  # (vocab, r)

    def _tfidf(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, text in enumerate(texts):
            counts = Counter(t for t in tokenize(text) if t in self.vocab)
            for term, c in counts.items():
                m[i, self.vocab[term]] = 1 + math.log(c)  # sublinear tf
        m *= self.idf
        return normalize(m) if len(texts) else m

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        df = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        terms = sorted(t for t, c in df.items() if c >= self.min_df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in terms], dtype=np.float32)

        X = self._tfidf(texts)                             # (n_chunks, vocab)
        _, S, Vt = np.linalg.svd(X, full_matrices=False)   # X = U S Vt
        rank = int((S > 1e-6).sum())
        # keeping every direction would reproduce plain TF-IDF; dropping the weakest
        # ones is what merges related words into shared "topics"
        r = max(1, min(self.dim, int(rank * self.keep)))
        self.components = Vt[:r].T.astype(np.float32)   # chunk coordinates = X @ V_r = U_r S_r
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.vocab:
            raise RuntimeError("LSAEmbedder must be fit before embedding")
        return normalize(self._tfidf(texts) @ self.components)

    def state(self) -> dict:
        return {"dim": self.dim, "min_df": self.min_df, "keep": self.keep, "vocab": list(self.vocab)}

    def arrays(self) -> dict:
        return {"idf": self.idf, "components": self.components}

    @classmethod
    def from_state(cls, state: dict, arrays: dict) -> "LSAEmbedder":
        e = cls(dim=state["dim"], min_df=state["min_df"], keep=state.get("keep", 0.5))
        e.vocab = {t: i for i, t in enumerate(state["vocab"])}
        e.idf = arrays["idf"]
        e.components = arrays["components"]
        return e


class APIEmbedder:
    """Embeddings from an OpenAI-compatible endpoint.

    Configured with EMBED_BASE_URL / EMBED_MODEL / EMBED_API_KEY, falling back
    to LLM_BASE_URL / LLM_API_KEY. Defaults target a local Ollama server.
    """

    name = "api"

    def __init__(self, model=None, base_url=None, api_key=None, batch_size=64, timeout=120):
        self.model = model or os.getenv("EMBED_MODEL", "nomic-embed-text")
        self.base_url = (base_url or os.getenv("EMBED_BASE_URL") or os.getenv("LLM_BASE_URL")
                         or "http://localhost:11434/v1").rstrip("/")
        self.api_key = api_key or os.getenv("EMBED_API_KEY") or os.getenv("LLM_API_KEY")
        self.batch_size = batch_size
        self.timeout = timeout

    def fit(self, texts):
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            data = post_json(f"{self.base_url}/embeddings", {"model": self.model, "input": batch},
                             api_key=self.api_key, timeout=self.timeout)
            rows = sorted(data["data"], key=lambda r: r["index"])
            out.extend(r["embedding"] for r in rows)
        return normalize(np.array(out, dtype=np.float32))

    def state(self) -> dict:
        return {"model": self.model, "base_url": self.base_url}

    def arrays(self) -> dict:
        return {}

    @classmethod
    def from_state(cls, state: dict, arrays: dict) -> "APIEmbedder":
        return cls(model=state["model"], base_url=state["base_url"])


EMBEDDERS = {"lsa": LSAEmbedder, "api": APIEmbedder}
