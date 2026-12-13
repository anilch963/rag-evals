"""Compare BM25, dense and hybrid retrieval on the same queries and metrics.

Usage:
    python -m rag_evals.compare
    python -m rag_evals.compare --k 1 3 5 10 --out results/comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dense import DEFAULT_MODEL, DenseRetriever, sentence_transformer_embedder
from .evaluate import DATA, evaluate_retriever, load_dataset
from .hybrid import HybridRetriever
from .retriever import BM25Retriever, Retriever


def compare_retrievers(retrievers: dict[str, Retriever], dataset: list[dict], ks: list[int]) -> dict[str, dict]:
    """Run Branch 01's evaluation, unchanged, once per retriever."""
    return {name: evaluate_retriever(r, dataset, ks) for name, r in retrievers.items()}


def first_relevant_rank(row: dict) -> int | None:
    """Rank of the first relevant doc, or None if it was missed."""
    return round(1 / row["rr"]) if row["rr"] else None


def head_to_head(a: dict, b: dict, metric: str) -> dict[str, list[str]]:
    """Compare two results query by query: which qids did each side win?"""
    outcome: dict[str, list[str]] = {"wins": [], "ties": [], "losses": []}
    for row_a, row_b in zip(a["per_query"], b["per_query"], strict=True):
        diff = row_a[metric] - row_b[metric]
        key = "ties" if abs(diff) < 1e-9 else "wins" if diff > 0 else "losses"
        outcome[key].append(row_a["qid"])
    return outcome


def print_comparison(results: dict[str, dict], ks: list[int]) -> None:
    names = list(results)
    max_k = max(ks)
    num_queries = results[names[0]]["num_queries"]

    print(f"\nRetriever comparison on {num_queries} queries (* = best)\n")
    header = f"{'metric':<12} | " + " | ".join(f"{n:>7}" for n in names)
    print(header)
    print("-" * len(header))
    rows = [(f"{label}@{k}", f"{key}@{k}") for k in ks
            for label, key in [("Hit", "hit"), ("Prec", "precision"), ("Recall", "recall"), ("NDCG", "ndcg")]]
    rows += [(f"MRR@{max_k}", "MRR"), (f"MAP@{max_k}", "MAP")]
    for label, key in rows:
        scores = [results[n]["summary"][key] for n in names]
        cells = [f"{s:.3f}{'*' if s == max(scores) else ' '}" for s in scores]
        print(f"{label:<12} | " + " | ".join(f"{c:>7}" for c in cells))

    print(f"\nRank of the first relevant doc per query (- = not in top {max_k})\n")
    print(f"{'qid':<4} | " + " | ".join(f"{n:>6}" for n in names) + " | question")
    for rows_for_query in zip(*(results[n]["per_query"] for n in names)):
        ranks = [first_relevant_rank(r) or "-" for r in rows_for_query]
        first = rows_for_query[0]
        print(f"{first['qid']:<4} | " + " | ".join(f"{r:>6}" for r in ranks) + f" | {first['question']}")

    metric = f"ndcg@{max_k}"
    print(f"\nHead to head on NDCG@{max_k}\n")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            h = head_to_head(results[a], results[b], metric)
            print(f"  {a} vs {b}: {len(h['wins'])} wins {h['wins']}, "
                  f"{len(h['ties'])} ties, {len(h['losses'])} losses {h['losses']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare BM25, dense and hybrid retrieval.")
    parser.add_argument("--corpus", default=DATA / "corpus.json")
    parser.add_argument("--dataset", default=DATA / "eval_dataset.json")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model name")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant")
    parser.add_argument("--out", help="optional path to save JSON results")
    args = parser.parse_args()

    ks = sorted(set(args.k))
    bm25 = BM25Retriever.from_json(args.corpus)
    dense = DenseRetriever.from_json(args.corpus, sentence_transformer_embedder(args.model))
    hybrid = HybridRetriever([bm25, dense], rrf_k=args.rrf_k)

    results = compare_retrievers({"bm25": bm25, "dense": dense, "hybrid": hybrid}, load_dataset(args.dataset), ks)
    print_comparison(results, ks)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
