"""Hybrid retrieval: merge several rankings with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from .retriever import Retriever


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], rrf_k: int = 60) -> list[str]:
    """Score each doc as the sum of 1 / (rrf_k + rank) over the rankings it appears in.

    Only ranks are used, never raw scores: BM25 scores are unbounded while cosine
    similarity is at most 1, so adding them directly would let BM25 dominate.

    rrf_k controls how much the top ranks stand out. With a large value, being
    found by *both* retrievers beats being ranked first by only one of them.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1 / (rrf_k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


class HybridRetriever:
    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, candidates: int = 10):
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k
        self.candidates = candidates

    def retrieve(self, query: str, k: int = 5) -> list[str]:
        # Fetch deeper than k: a doc ranked just below k by both retrievers can
        # still deserve a place in the fused top k.
        depth = max(k, self.candidates)
        return reciprocal_rank_fusion([r.retrieve(query, depth) for r in self.retrievers], self.rrf_k)[:k]
