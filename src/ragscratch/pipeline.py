"""The RAG pipeline: load -> chunk -> index -> retrieve -> answer.

    rag = RAG.from_paths("examples/docs")
    answer = rag.ask("How many days of annual leave do employees get?")
    print(answer.text)

An index can be saved to a directory and loaded later without re-embedding.
"""

import json
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_documents
from .documents import Document, load_paths
from .embeddings import EMBEDDERS
from .generation import Answer, ExtractiveAnswerer, LLMAnswerer
from .llm import ChatClient
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever

INDEX_VERSION = 1
RETRIEVERS = ("bm25", "dense", "hybrid")


class RAG:
    def __init__(self, chunk_size: int = 180, overlap: int = 30, embedder="lsa", llm=None, **embedder_kwargs):
        self.chunk_size = chunk_size
        self.overlap = overlap
        if isinstance(embedder, str):
            embedder = EMBEDDERS[embedder](**embedder_kwargs)
        self.embedder = embedder
        self.llm = llm
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self._retrievers = {}
        self._vectors = None

    # -- building -----------------------------------------------------------

    @classmethod
    def from_paths(cls, paths, **kwargs) -> "RAG":
        rag = cls(**kwargs)
        rag.add_documents(load_paths(paths))
        return rag.build()

    def add_documents(self, docs: list[Document]) -> "RAG":
        known = {d.source for d in self.documents}
        new = [d for d in docs if d.source not in known]
        self.documents.extend(new)
        self.chunks.extend(chunk_documents(new, self.chunk_size, self.overlap))
        self._retrievers = {}
        return self

    def add_paths(self, paths) -> "RAG":
        return self.add_documents(load_paths(paths))

    def build(self, vectors=None) -> "RAG":
        if not self.chunks:
            raise ValueError("no chunks to index: add some documents first")
        texts = [c.indexed_text() for c in self.chunks]
        if vectors is None:
            self.embedder.fit(texts)
        bm25 = BM25Retriever(self.chunks)
        dense = DenseRetriever(self.chunks, self.embedder, vectors)
        self._vectors = dense.store.vectors
        self._retrievers = {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}
        return self

    def _retriever(self, name: str):
        if not self._retrievers:
            self.build()
        if name not in self._retrievers:
            raise ValueError(f"unknown retriever {name!r}; choose from {RETRIEVERS}")
        return self._retrievers[name]

    # -- querying -----------------------------------------------------------

    def search(self, query: str, k: int = 4, retriever: str = "hybrid"):
        return self._retriever(retriever).search(query, k)

    def answerer(self, mode: str = "auto"):
        if mode == "auto":
            mode = "llm" if (self.llm or ChatClient.from_env()) else "extractive"
        if mode == "llm":
            return LLMAnswerer(self.llm or ChatClient())
        if mode == "extractive":
            return ExtractiveAnswerer(idf=self._retriever("bm25").bm25.idf)
        raise ValueError(f"unknown mode {mode!r}; choose auto, llm or extractive")

    def ask(self, question: str, k: int = 4, retriever: str = "hybrid", mode: str = "auto") -> Answer:
        hits = self.search(question, k, retriever)
        return self.answerer(mode).answer(question, hits)

    def stats(self) -> dict:
        return {
            "documents": len(self.documents) or len({c.source for c in self.chunks}),
            "chunks": len(self.chunks),
            "avg_chunk_words": round(sum(len(c.text.split()) for c in self.chunks) / max(len(self.chunks), 1), 1),
            "embedder": self.embedder.name,
            "vector_dim": int(self._vectors.shape[1]) if self._vectors is not None else None,
        }

    # -- persistence ----------------------------------------------------------

    def save(self, path) -> Path:
        if not self._retrievers:
            self.build()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        config = {
            "version": INDEX_VERSION,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "embedder": {"name": self.embedder.name, "state": self.embedder.state()},
            "sources": sorted({c.source for c in self.chunks}),
        }
        (path / "config.json").write_text(json.dumps(config, indent=2))
        with open(path / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        np.save(path / "vectors.npy", self._vectors)
        np.savez(path / "embedder.npz", **self.embedder.arrays())
        return path

    @classmethod
    def load(cls, path, llm=None) -> "RAG":
        path = Path(path)
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"no index found at {path} (run `ragscratch index` first)")
        config = json.loads((path / "config.json").read_text())
        if config.get("version") != INDEX_VERSION:
            raise ValueError(f"index version {config.get('version')} is not supported; rebuild it")
        emb_cfg = config["embedder"]
        arrays = dict(np.load(path / "embedder.npz"))
        embedder = EMBEDDERS[emb_cfg["name"]].from_state(emb_cfg["state"], arrays)
        rag = cls(config["chunk_size"], config["overlap"], embedder=embedder, llm=llm)
        with open(path / "chunks.jsonl", encoding="utf-8") as f:
            rag.chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
        return rag.build(vectors=np.load(path / "vectors.npy"))
