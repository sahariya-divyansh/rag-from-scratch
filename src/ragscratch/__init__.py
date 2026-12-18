"""Retrieval-augmented generation, built from first principles."""

from .chunking import Chunk, chunk_document, chunk_documents
from .documents import Document, load_file, load_paths
from .generation import NO_ANSWER, Answer, ExtractiveAnswerer, LLMAnswerer
from .llm import ChatClient
from .pipeline import RAG
from .retrieval import BM25Retriever, DenseRetriever, Hit, HybridRetriever, reciprocal_rank_fusion

__version__ = "0.1.0"

__all__ = [
    "RAG", "Answer", "Chunk", "Document", "Hit", "ChatClient", "NO_ANSWER",
    "BM25Retriever", "DenseRetriever", "HybridRetriever", "ExtractiveAnswerer", "LLMAnswerer",
    "chunk_document", "chunk_documents", "load_file", "load_paths", "reciprocal_rank_fusion",
]
