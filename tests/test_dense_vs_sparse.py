"""Checks for dense and hybrid retrieval.

The embeddings here are tiny hand-made vectors, so the tests are fast, need no
model download, and every expected ranking can be worked out on paper.
"""

import numpy as np
import pytest

from rag_evals.compare import compare_retrievers, first_relevant_rank, head_to_head
from rag_evals.dense import DenseRetriever
from rag_evals.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag_evals.retriever import BM25Retriever

DOCS = [
    {"id": "d1", "title": "", "text": "cats purr"},
    {"id": "d2", "title": "", "text": "dogs bark"},
    {"id": "d3", "title": "", "text": "error code E404"},
]


def fake_embed(texts):
    """Axes: (cat-ness, dog-ness). Knows synonyms, but not the error code."""
    meaning = {"cats": (5, 0), "feline": (1, 0), "dogs": (0, 5), "canine": (0, 1)}
    return np.array([np.sum([meaning.get(w, (0, 0)) for w in t.split()], axis=0) for t in texts])


class FixedRetriever:
    def __init__(self, ranking):
        self.ranking = ranking

    def retrieve(self, query, k):
        return self.ranking[:k]


def test_dense_matches_meaning_where_bm25_finds_nothing():
    assert BM25Retriever(DOCS).retrieve("canine", k=1) == []
    assert DenseRetriever(DOCS, fake_embed).retrieve("canine", k=1) == ["d2"]


def test_dense_uses_cosine_not_vector_length():
    vectors = {"long": (10, 10), "aligned": (1, 0), "query": (1, 0)}
    docs = [{"id": t, "text": t} for t in ("long", "aligned")]
    dense = DenseRetriever(docs, lambda texts: np.array([vectors[t.strip()] for t in texts]))
    # Raw dot product would prefer "long" (10 > 1); cosine prefers "aligned".
    assert dense.retrieve("query", k=2) == ["aligned", "long"]


def test_dense_always_returns_k_docs_even_for_nonsense():
    assert len(DenseRetriever(DOCS, fake_embed).retrieve("zzz", k=3)) == 3
    assert BM25Retriever(DOCS).retrieve("zzz", k=3) == []


def test_rrf_rewards_agreement():
    # B: 1/62 + 1/61 = 0.0325   A: 1/61 = 0.0164   C: 1/62 = 0.0161
    assert reciprocal_rank_fusion([["A", "B"], ["B", "C"]]) == ["B", "A", "C"]


def test_rrf_k_trades_top_rank_against_agreement():
    rankings = [["A", "X", "B"], ["Y", "Z", "B"]]
    # rrf_k=60: B = 2/63 = 0.032 beats A = 1/61 = 0.016
    assert reciprocal_rank_fusion(rankings, rrf_k=60)[0] == "B"
    # rrf_k=0:  B = 2/3 = 0.67 loses to A = 1/1
    assert reciprocal_rank_fusion(rankings, rrf_k=0)[0] == "A"


def test_hybrid_fetches_deeper_than_k():
    a, b = FixedRetriever(["A", "B"]), FixedRetriever(["C", "B"])
    assert HybridRetriever([a, b], candidates=2).retrieve("q", k=1) == ["B"]
    assert HybridRetriever([a, b], candidates=1).retrieve("q", k=1) == ["A"]


def test_hybrid_covers_both_failure_modes():
    bm25, dense = BM25Retriever(DOCS), DenseRetriever(DOCS, fake_embed)
    hybrid = HybridRetriever([bm25, dense])
    assert hybrid.retrieve("canine", k=1) == ["d2"]  # only dense understands it
    assert hybrid.retrieve("E404", k=1) == ["d3"]    # only BM25 matches it


def test_compare_and_head_to_head():
    dataset = [
        {"qid": "q1", "question": "x", "relevant": {"A": 1}},
        {"qid": "q2", "question": "x", "relevant": {"B": 1}},
        {"qid": "q3", "question": "x", "relevant": {"C": 1}},
    ]
    results = compare_retrievers(
        {"a": FixedRetriever(["A", "B"]), "b": FixedRetriever(["B", "A"])}, dataset, ks=[1, 2]
    )
    assert results["a"]["summary"]["MRR"] == pytest.approx((1 + 1 / 2 + 0) / 3, abs=1e-4)
    assert [first_relevant_rank(r) for r in results["a"]["per_query"]] == [1, 2, None]
    assert head_to_head(results["a"], results["b"], "ndcg@2") == {
        "wins": ["q1"], "ties": ["q3"], "losses": ["q2"],
    }
