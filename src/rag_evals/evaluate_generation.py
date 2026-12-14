"""Evaluate generated answers with an LLM judge.

Usage:
    python -m rag_evals.evaluate_generation probes      # is the judge any good? (run this first)
    python -m rag_evals.evaluate_generation pipeline    # retrieve -> generate -> judge
    python -m rag_evals.evaluate_generation pipeline --retriever bm25 --k 3 --out results/gen.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from threading import Lock
from typing import Callable

from .dense import DenseRetriever, sentence_transformer_embedder
from .evaluate import DATA, load_dataset
from .generator import generate_answer
from .hybrid import HybridRetriever
from .llm import DEFAULT_MODEL, LLM, ClaudeLLM, LLMError
from .metrics.generation import (
    Embedder,
    Score,
    answer_correctness,
    answer_relevancy,
    extract_claims,
    faithfulness,
)
from .retriever import BM25Retriever, Retriever

METRICS = ["faithfulness", "relevancy", "correctness"]


def score_sample(judge: LLM, embed: Embedder, sample: dict) -> dict:
    """Score one {question, contexts, answer, reference} on all three metrics."""
    question, answer = sample["question"], sample["answer"]
    claims = extract_claims(judge, question, answer)  # shared by two metrics
    reference_claims = extract_claims(judge, question, sample["reference"])
    scores: dict[str, Score] = {
        "faithfulness": faithfulness(judge, claims, sample["contexts"]),
        "relevancy": answer_relevancy(judge, embed, question, answer),
        "correctness": answer_correctness(judge, claims, answer, reference_claims, sample["reference"]),
    }
    return {
        **sample,
        "reference_claims": reference_claims,
        "scores": {name: s.value for name, s in scores.items()},
        "details": {name: s.details for name, s in scores.items()},
    }


def run_all(samples: list[dict], score: Callable[[dict], dict], workers: int) -> list[dict]:
    """Score samples in parallel. A failed judgement is recorded as an error, never as 0."""

    def safe(sample: dict) -> dict:
        try:
            return score(sample)
        except LLMError as e:
            return {**sample, "error": str(e)}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(safe, samples))


def summarize(rows: list[dict], metrics: list[str] = METRICS) -> dict[str, dict]:
    """Mean per metric over the rows where it applies, with the count behind each mean."""
    summary = {}
    for m in metrics:
        values = [r["scores"][m] for r in rows if "error" not in r and r["scores"][m] is not None]
        summary[m] = {"mean": round(mean(values), 4) if values else None, "n": len(values)}
    return summary


def band(value: float | None) -> str:
    """Coarse on purpose. Even good answers only reach a relevancy of about 0.7,
    because two differently worded questions rarely have a cosine close to 1."""
    if value is None:
        return "n/a"
    return "high" if value >= 0.6 else "low" if value <= 0.5 else "mid"


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def print_probes(rows: list[dict]) -> None:
    print("\nJudge probes: answers with a known flaw. Does each metric react as it should?\n")
    print(f"{'probe':<14} | " + " | ".join(f"{m:<18}" for m in METRICS))
    print("-" * 78)
    passed = 0
    for r in rows:
        if "error" in r:
            print(f"{r['id']:<14} | ERROR {r['error']}")
            continue
        cells = []
        for m in METRICS:
            value, want = r["scores"][m], r["expected"][m]
            ok = band(value) == want
            passed += ok
            cells.append(f"{_fmt(value):<5}{'ok' if ok else 'WANTED ' + want:<13}")
        print(f"{r['id']:<14} | " + " | ".join(cells))
    print(f"\n{passed}/{len(rows) * len(METRICS)} as expected")


def print_pipeline(rows: list[dict], summary: dict[str, dict]) -> None:
    print(f"\nGeneration evaluation on {len(rows)} questions\n")
    print(f"{'qid':<4} | " + " | ".join(f"{m:>12}" for m in METRICS) + " | question")
    print("-" * 100)
    for r in rows:
        cells = [f"{'ERROR':>12}"] * 3 if "error" in r else [f"{_fmt(r['scores'][m]):>12}" for m in METRICS]
        print(f"{r['qid']:<4} | " + " | ".join(cells) + f" | {r['question']}")
    print(f"{'mean':<4} | " + " | ".join(f"{_fmt(summary[m]['mean']):>12}" for m in METRICS) + " |")
    print(f"{'n':<4} | " + " | ".join(f"{summary[m]['n']:>12}" for m in METRICS) + " |")

    print("\nWhy points were lost:")
    for r in rows:
        if "error" in r:
            print(f"  {r['qid']}: not scored, {r['error']}")
            continue
        d = r["details"]
        lines = [f"hallucinated:   {u['claim']}" for u in d["faithfulness"]["unsupported"]]
        lines += [f"wrong or extra: {u['claim']}" for u in d["correctness"]["wrong_or_extra"]]
        lines += [f"missing:        {c}" for c in d["correctness"]["missing"]]
        if d["relevancy"]["noncommittal"]:
            lines.append("did not answer")
        if lines:
            print(f"  {r['qid']}: {r['answer']}")
            print("\n".join(f"      {line}" for line in lines))


def build_retriever(name: str, docs: list[dict], embed: Embedder) -> Retriever:
    if name == "bm25":
        return BM25Retriever(docs)
    dense = DenseRetriever(docs, embed)
    return dense if name == "dense" else HybridRetriever([BM25Retriever(docs), dense])


def run_pipeline(
    items: list[dict], docs: list[dict], retriever: Retriever, generator: LLM, judge: LLM,
    embed: Embedder, k: int, workers: int,
) -> list[dict]:
    """The full RAG loop for every question: retrieve, generate, judge."""
    texts = {d["id"]: f"{d['title']}: {d['text']}" for d in docs}

    def answer_and_score(item: dict) -> dict:
        retrieved = retriever.retrieve(item["question"], k)
        contexts = [texts[doc_id] for doc_id in retrieved]
        answer = generate_answer(generator, item["question"], contexts)
        return score_sample(judge, embed, {**item, "retrieved": retrieved, "contexts": contexts, "answer": answer})

    return run_all(items, answer_and_score, workers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated answers with an LLM judge.")
    parser.add_argument("mode", choices=["probes", "pipeline"])
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="dense")
    parser.add_argument("--k", type=int, default=3, help="documents passed to the generator")
    parser.add_argument("--generator-model", default=DEFAULT_MODEL)
    parser.add_argument("--judge-model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="only the first N samples, for a cheap trial run")
    parser.add_argument("--workers", type=int, default=4, help="samples scored in parallel")
    parser.add_argument("--out", help="optional path to save JSON results")
    args = parser.parse_args()

    generator, judge = ClaudeLLM(args.generator_model), ClaudeLLM(args.judge_model)
    model, lock = sentence_transformer_embedder(), Lock()

    def embed(texts):
        with lock:  # the local embedding model is shared by all worker threads
            return model(texts)

    try:
        if args.mode == "probes":
            samples = load_dataset(DATA / "judge_probes.json")[: args.limit]
            rows = run_all(samples, lambda s: score_sample(judge, embed, s), args.workers)
            print_probes(rows)
        else:
            docs = load_dataset(DATA / "corpus.json")
            items = load_dataset(DATA / "eval_dataset.json")[: args.limit]
            retriever = build_retriever(args.retriever, docs, embed)
            rows = run_pipeline(items, docs, retriever, generator, judge, embed, args.k, args.workers)
            print_pipeline(rows, summarize(rows))
    except TypeError as e:  # what the SDK raises when it finds no credentials
        if "authentication" not in str(e):
            raise
        raise SystemExit("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.") from None

    for role, llm in [("generator", generator), ("judge", judge)]:
        if llm.calls:
            print(f"\n{role}: {llm.model}, {llm.calls} calls, {llm.input_tokens} input + {llm.output_tokens} output tokens")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        result = {"config": vars(args), "summary": summarize(rows), "rows": rows}
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
