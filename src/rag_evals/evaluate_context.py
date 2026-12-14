"""Evaluate the retrieved context with an LLM judge. No answer is generated.

Usage:
    python -m rag_evals.evaluate_context probes                      # can the judge be trusted?
    python -m rag_evals.evaluate_context compare                     # BM25 vs dense vs hybrid
    python -m rag_evals.evaluate_context compare --retrievers dense --k 5 --out results/context.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dense import sentence_transformer_embedder
from .evaluate import DATA, load_dataset
from .evaluate_generation import build_retriever, run_all, summarize
from .llm import DEFAULT_MODEL, LLM, ClaudeLLM
from .metrics import average_precision, recall_at_k
from .metrics.context import attribute_claims, context_precision, context_recall
from .metrics.generation import extract_claims
from .retriever import Retriever

# The same two questions, answered by the judge (claims) and by Branch 01's labels (ids).
METRICS = ["recall", "precision", "id_recall", "id_precision"]


def score_context(judge: LLM, claims: list[str], contexts: list[str]) -> dict:
    """One judge call, two metrics."""
    attributions = attribute_claims(judge, claims, contexts)
    recall = context_recall(claims, attributions)
    precision = context_precision(attributions, len(contexts))
    return {
        "scores": {"recall": recall.value, "precision": precision.value},
        "missing": recall.details["missing"],
        "useful": precision.details["useful"],
        "attributions": [a.model_dump() for a in attributions],
    }


def score_ids(retrieved: list[str], relevant: dict[str, float], k: int) -> dict[str, float | None]:
    """Branch 01's metrics on the same ranking. Precision uses the same formula as
    context_precision: only relevant docs that were retrieved count."""
    found = [doc for doc in retrieved if relevant.get(doc, 0) > 0]
    return {
        "id_recall": recall_at_k(retrieved, relevant, k),
        "id_precision": average_precision(retrieved, found) if retrieved else None,
    }


def compare_contexts(
    items: list[dict], docs: list[dict], retrievers: dict[str, Retriever], judge: LLM, k: int, workers: int
) -> dict[str, list[dict]]:
    """Score every retriever on every question."""
    texts = {d["id"]: f"{d['title']}: {d['text']}" for d in docs}

    # Split each reference answer once, so all retrievers are graded on identical claims.
    items = run_all(items, lambda i: {**i, "claims": extract_claims(judge, i["question"], i["reference"])}, workers)

    def score(sample: dict) -> dict:
        if "error" in sample:
            return sample
        result = score_context(judge, sample["claims"], [texts[doc_id] for doc_id in sample["retrieved"]])
        result["scores"].update(score_ids(sample["retrieved"], sample["relevant"], k))
        return {**sample, **result}

    samples = [{**item, "retriever": name, "retrieved": r.retrieve(item["question"], k)}
               for name, r in retrievers.items() for item in items]
    rows = run_all(samples, score, workers)
    return {name: [r for r in rows if r["retriever"] == name] for name in retrievers}


def label_disagreements(results: dict[str, list[dict]]) -> dict[str, list[str]]:
    """Retrieved docs where the judge and the hand-made labels do not agree."""
    useful_unlabelled, labelled_unused = set(), set()
    for row in (r for rows in results.values() for r in rows if "error" not in r):
        useful = {row["retrieved"][rank - 1] for rank in row["useful"]}
        labelled = {doc for doc, grade in row["relevant"].items() if grade > 0} & set(row["retrieved"])
        useful_unlabelled |= {f"{row['qid']}/{doc}" for doc in useful - labelled}
        labelled_unused |= {f"{row['qid']}/{doc} (grade {row['relevant'][doc]})" for doc in labelled - useful}
    return {"useful_unlabelled": sorted(useful_unlabelled), "labelled_unused": sorted(labelled_unused)}


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def print_probes(rows: list[dict]) -> None:
    print("\nContext probes: contexts with a known score. Does the judge find it?\n")
    print(f"{'probe':<19} | {'recall':<16} | {'precision':<16} | why")
    print("-" * 110)
    passed = 0
    for r in rows:
        if "error" in r:
            print(f"{r['id']:<19} | ERROR {r['error']}")
            continue
        cells = []
        for m in ["recall", "precision"]:
            value, want = r["scores"][m], r["expected"][m]
            ok = value is not None and abs(value - want) < 0.01
            passed += ok
            cells.append(f"{_fmt(value):<5}{'ok' if ok else f'WANTED {want:.2f}':<11}")
        print(f"{r['id']:<19} | " + " | ".join(cells) + f" | {r['why']}")
    print(f"\n{passed}/{len(rows) * 2} as expected")


def print_comparison(results: dict[str, list[dict]], k: int) -> None:
    num = len(next(iter(results.values())))
    print(f"\nContext evaluation on {num} questions, k = {k}")
    print("claims = LLM judge + reference answer    ids = hand-labelled documents (Branch 01)\n")
    print(f"{'':<9} | {'recall':^15} | {'precision':^19} |")
    print(f"{'retriever':<9} | {'claims':>7} {'ids':>7} | {'claims':>7} {'ids':>7} {'n':>3} | useful docs")
    print("-" * 70)
    for name, rows in results.items():
        summary = summarize(rows, METRICS)
        s = {m: _fmt(v["mean"]) for m, v in summary.items()}
        scored = [r for r in rows if "error" not in r]
        useful, total = sum(len(r["useful"]) for r in scored), sum(len(r["retrieved"]) for r in scored)
        print(f"{name:<9} | {s['recall']:>7} {s['id_recall']:>7} | {s['precision']:>7} {s['id_precision']:>7} "
              f"{summary['precision']['n']:>3} | "  # n < questions: some had nothing retrieved, so no ranking to score
              f"{useful} of {total} retrieved")

    for name, rows in results.items():
        print(f"\n{name}: evidence the generator never sees")
        problems = [r for r in rows if "error" in r or r["missing"]]
        if not problems:
            print("  none")
        for r in problems:
            if "error" in r:
                print(f"  {r['qid']}: not scored, {r['error']}")
            else:
                print(f"  {r['qid']}: {r['question']}  (got {r['retrieved']})")
                print("\n".join(f"      missing: {c}" for c in r["missing"]))

    d = label_disagreements(results)
    print("\nJudge vs hand-made labels (question/document)")
    print(f"  judged useful, but not labelled: {', '.join(d['useful_unlabelled']) or 'none'}")
    print(f"  labelled, but not needed:        {', '.join(d['labelled_unused']) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieved context with an LLM judge.")
    parser.add_argument("mode", choices=["probes", "compare"])
    names = ["bm25", "dense", "hybrid"]
    parser.add_argument("--retrievers", nargs="+", choices=names, default=names)
    parser.add_argument("--k", type=int, default=3, help="documents passed to the generator")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="only the first N samples, for a cheap trial run")
    parser.add_argument("--workers", type=int, default=4, help="judge calls made in parallel")
    parser.add_argument("--out", help="optional path to save JSON results")
    args = parser.parse_args()

    judge = ClaudeLLM(args.judge_model)
    try:
        if args.mode == "probes":
            probes = load_dataset(DATA / "context_probes.json")[: args.limit]
            rows = run_all(probes, lambda p: {**p, **score_context(judge, p["claims"], p["contexts"])}, args.workers)
            print_probes(rows)
            result = {"config": vars(args), "rows": rows}
        else:
            docs = load_dataset(DATA / "corpus.json")
            items = load_dataset(DATA / "eval_dataset.json")[: args.limit]
            embed = sentence_transformer_embedder() if set(args.retrievers) != {"bm25"} else None
            retrievers = {name: build_retriever(name, docs, embed) for name in args.retrievers}
            results = compare_contexts(items, docs, retrievers, judge, args.k, args.workers)
            print_comparison(results, args.k)
            summary = {name: summarize(rows, METRICS) for name, rows in results.items()}
            result = {"config": vars(args), "summary": summary, "rows": results}
    except TypeError as e:  # what the SDK raises when it finds no credentials
        if "authentication" not in str(e):
            raise
        raise SystemExit("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.") from None

    print(f"\njudge: {judge.model}, {judge.calls} calls, {judge.input_tokens} input + {judge.output_tokens} output tokens")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
