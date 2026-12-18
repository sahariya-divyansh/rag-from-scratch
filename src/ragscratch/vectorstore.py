"""An in-memory vector store: a matrix of normalised vectors and a dot product.

For tens of thousands of chunks a brute-force matrix-vector product is fast
(milliseconds) and exact. Approximate indexes (HNSW, IVF) only start to pay
off well beyond that.
"""

import numpy as np

from .embeddings import normalize


class VectorStore:
    def __init__(self, dim: int | None = None):
        self.vectors = np.zeros((0, dim or 0), dtype=np.float32)

    def __len__(self):
        return len(self.vectors)

    def add(self, vectors: np.ndarray) -> None:
        vectors = normalize(vectors)
        if len(self.vectors) == 0:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Indices and cosine similarities of the k nearest vectors."""
        if len(self.vectors) == 0:
            return []
        q = normalize(query.reshape(1, -1))[0]
        sims = self.vectors @ q
        k = min(k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]   # O(n) selection, then sort only k items
        idx = idx[np.argsort(-sims[idx], kind="stable")]
        return [(int(i), float(sims[i])) for i in idx]
