"""Dense retrieval: rank documents by embedding similarity.

BM25 matches words. An embedding model maps text to a vector so that texts with
similar *meaning* end up close together, even when they share no words.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Takes N texts, returns an array of shape (N, dim).
Embedder = Callable[[Sequence[str]], np.ndarray]


def sentence_transformer_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """A local embedding model: no API key, downloaded once on first use."""
    # Imported here because it loads torch, which BM25 and the tests don't need.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(list(texts), show_progress_bar=False)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class DenseRetriever:
    """Exact (brute-force) cosine search. A vector database does the same job
    approximately, which only matters once the corpus is large.

    Unlike BM25, every document gets a score, so this always returns k docs,
    even when none of them is relevant.
    """

    def __init__(self, docs: list[dict], embed: Embedder | None = None):
        self.embed = embed or sentence_transformer_embedder()
        self.ids = [d["id"] for d in docs]
        # Same text as BM25 indexes, so the comparison is fair.
        self.vectors = _normalize(self.embed([f"{d.get('title', '')} {d['text']}" for d in docs]))

    def retrieve(self, query: str, k: int = 5) -> list[str]:
        scores = self.vectors @ _normalize(self.embed([query]))[0]
        ranked = sorted(zip(scores, self.ids), key=lambda s: (-s[0], s[1]))
        return [doc_id for _, doc_id in ranked[:k]]

    @classmethod
    def from_json(cls, path: str | Path, embed: Embedder | None = None) -> "DenseRetriever":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), embed)
