import numpy as np
import pytest

from ragscratch.bm25 import BM25
from ragscratch.chunking import Chunk
from ragscratch.embeddings import LSAEmbedder
from ragscratch.retrieval import Hit, reciprocal_rank_fusion
from ragscratch.vectorstore import VectorStore


def test_bm25_prefers_rare_terms_and_short_docs():
    corpus = [
        ["drone", "battery", "charge"],
        ["drone", "drone", "drone", "camera"],
        ["leave", "policy", "drone"],
        ["battery"] + ["filler"] * 30,
    ]
    bm25 = BM25().fit(corpus)
    assert bm25.idf["battery"] > bm25.idf["drone"]  # "drone" is in 3 of 4 docs
    ranked = [i for i, _ in bm25.top_k(["battery"], 4)]
    assert ranked[:2] == [0, 3]                      # the short doc wins
    assert bm25.top_k(["unknown"], 3) == []


def test_bm25_tf_saturates():
    bm25 = BM25(k1=1.2).fit([["a"] * 1 + ["x"] * 9, ["a"] * 9 + ["x"] * 1])
    s = bm25.scores(["a"])
    assert s[1] > s[0]
    assert s[1] < 9 * s[0]   # nine occurrences are worth far less than nine times one


def test_vector_store_returns_nearest_first():
    store = VectorStore()
    store.add(np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]], dtype=np.float32))
    hits = store.search(np.array([1, 0, 0], dtype=np.float32), k=2)
    assert [i for i, _ in hits] == [0, 2]
    assert hits[0][1] == pytest.approx(1.0)


def _hit(cid, rank):
    c = Chunk(id=cid, doc_id="d", source="s", title="t", section="", text=cid, start=0, end=1, index=0)
    return Hit(c, 0.0, rank, "x")


def test_reciprocal_rank_fusion():
    a = [_hit("x", 1), _hit("y", 2), _hit("z", 3)]
    b = [_hit("y", 1), _hit("z", 2), _hit("w", 3)]
    fused = reciprocal_rank_fusion([a, b], k=60)
    ids = [cid for cid, _, _ in fused]
    assert ids[0] == "y"   # ranked high by both
    assert set(ids) == {"x", "y", "z", "w"}
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_lsa_relates_cooccurring_words():
    texts = [
        "battery charge charger power", "battery power cell charge",
        "leave holiday vacation days", "vacation holiday leave request",
        "charger power cable battery", "holiday days leave vacation",
    ]
    emb = LSAEmbedder(dim=2, keep=1.0).fit(texts)
    vecs = emb.embed(texts + ["cable"])
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-5)
    cable = vecs[-1]
    # "cable" only appears in one battery document, but lands near all of them
    assert cable @ vecs[1] > cable @ vecs[3]
