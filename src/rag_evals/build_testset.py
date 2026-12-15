"""Generate a synthetic golden dataset, then check whether it can be trusted.

Usage:
    python -m rag_evals.build_testset generate --limit 2                    # cheap trial run
    python -m rag_evals.build_testset generate --out data/synthetic_dataset.json
    python -m rag_evals.build_testset compare                               # free: synthetic sample vs hand-written
    python -m rag_evals.build_testset compare --dataset data/synthetic_dataset.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from threading import Lock

from .compare import compare_retrievers
from .dense import DenseRetriever, sentence_transformer_embedder
from .evaluate import DATA, load_dataset
from .evaluate_generation import run_all
from .hybrid import HybridRetriever
from .llm import DEFAULT_MODEL, ClaudeLLM
from .retriever import BM25Retriever, Retriever
from .synthetic import as_text, build, pair_seeds, single_seeds, word_overlap


def describe(dataset: list[dict], docs: list[dict]) -> dict:
    """How much of the corpus is tested, and how much wording leaks into the questions."""
    texts = {d["id"]: as_text(d) for d in docs}
    best = {i["qid"]: [d for d, grade in i["relevant"].items() if grade == 3] for i in dataset}
    covered = {d for ids in best.values() for d in ids}
    return {
        "questions": len(dataset),
        "overlap": mean(word_overlap(i["question"], " ".join(texts[d] for d in best[i["qid"]])) for i in dataset),
        "never_asked": [d["id"] for d in docs if d["id"] not in covered],
    }


def by_group(hand_written: list[dict], synthetic: list[dict]) -> dict[str, list[dict]]:
    styles = list(dict.fromkeys(i["style"] for i in synthetic))
    return {"hand-written": hand_written, "synthetic": synthetic,
            **{f"  {s}": [i for i in synthetic if i["style"] == s] for s in styles}}


def print_compare(groups: dict[str, list[dict]], docs: list[dict], retrievers: dict[str, Retriever], k: int) -> None:
    metric = f"ndcg@{k}"
    print(f"\nDoes the synthetic dataset lead to the same conclusion? (NDCG@{k}, * = best)\n")
    header = f"{'dataset':<14} | {'n':>3} | {'overlap':>7} | " + " | ".join(f"{n:>7}" for n in retrievers)
    print(header)
    print("-" * len(header))
    for name, dataset in groups.items():
        results = compare_retrievers(retrievers, dataset, [k])
        scores = [r["summary"][metric] for r in results.values()]
        cells = [f"{s:.3f}{'*' if s == max(scores) else ' '}" for s in scores]
        print(f"{name:<14} | {len(dataset):>3} | {describe(dataset, docs)['overlap']:>7.2f} | "
              + " | ".join(f"{c:>7}" for c in cells))
    print("\noverlap = share of the question's words that also occur in its best documents")
    for name in ["hand-written", "synthetic"]:
        never = describe(groups[name], docs)["never_asked"]
        print(f"documents never asked about, {name}: {', '.join(never) or 'none'}")


def print_build(accepted: list[dict], rejected: list[dict]) -> None:
    print(f"\nAccepted {len(accepted)}, rejected {len(rejected)}\n")
    for c in accepted:
        print(f"  {c['qid']} {c['style']:<9} {c['question']}\n        -> {c['reference']}  {c['relevant']}")
    if rejected:
        reasons = Counter(r["problem"].split(":")[0].split(" (")[0] for r in rejected)
        print("\nRejected:", ", ".join(f"{n}x {reason}" for reason, n in reasons.most_common()))
        for r in rejected:
            print(f"  {r.get('question', r['sources'])}\n        {r['problem']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and check a synthetic golden dataset.")
    parser.add_argument("mode", choices=["generate", "compare"])
    parser.add_argument("--dataset", default=DATA / "synthetic_sample.json", help="compare: the synthetic dataset")
    parser.add_argument("--k", type=int, default=5, help="compare: cut-off for NDCG")
    parser.add_argument("--pairs", type=int, default=5, help="generate: number of multi-document questions")
    parser.add_argument("--limit", type=int, help="generate: only the first N documents, and no pairs")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", help="generate: where to save the dataset (rejected ones are saved next to it)")
    args = parser.parse_args()

    docs, hand_written = load_dataset(DATA / "corpus.json"), load_dataset(DATA / "eval_dataset.json")
    model, lock = sentence_transformer_embedder(), Lock()

    def embed(texts):
        with lock:  # the local embedding model is shared by all worker threads
            return model(texts)

    bm25, dense = BM25Retriever(docs), DenseRetriever(docs, embed)

    if args.mode == "compare":
        retrievers = {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}
        print_compare(by_group(hand_written, load_dataset(args.dataset)), docs, retrievers, args.k)
        return

    seeds = single_seeds(docs)[: args.limit] + ([] if args.limit else pair_seeds(docs, embed, args.pairs))
    llm = ClaudeLLM(args.model)
    try:
        accepted, rejected = build(llm, docs, seeds, [bm25, dense], embed, run_all, args.workers)
    except TypeError as e:  # what the SDK raises when it finds no credentials
        if "authentication" not in str(e):
            raise
        raise SystemExit("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.") from None
    print_build(accepted, rejected)
    print(f"\n{llm.model}: {llm.calls} calls, {llm.input_tokens} input + {llm.output_tokens} output tokens")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(accepted, indent=2, ensure_ascii=False), encoding="utf-8")
        out.with_suffix(".rejected.json").write_text(json.dumps(rejected, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved to {out}. Read every question before you use it.")


if __name__ == "__main__":
    main()
