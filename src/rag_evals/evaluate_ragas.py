"""Score the same samples with our metrics and with RAGAS, side by side.

Usage:
    python -m rag_evals.evaluate_ragas probes                 # answers with a known score: who gets them right?
    python -m rag_evals.evaluate_ragas pipeline --limit 2     # real RAG answers: where do the two disagree?
    python -m rag_evals.evaluate_ragas pipeline --out results/ragas.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from threading import Lock

from .dense import sentence_transformer_embedder
from .evaluate import DATA, load_dataset
from .evaluate_context import score_context
from .evaluate_generation import _fmt, band, build_retriever, run_all, score_sample
from .generator import generate_answer
from .llm import DEFAULT_MODEL, LLM, ClaudeLLM
from .metrics.generation import Embedder
from .ragas_metrics import CONTEXT, GENERATION, score_with_ragas
from .retriever import Retriever

METRICS = GENERATION + CONTEXT


def load_probes() -> list[dict]:
    """Branch 03's answer probes and Branch 04's context probes in one list."""
    answers = [{**p, "metrics": GENERATION} for p in load_dataset(DATA / "judge_probes.json")]
    contexts = [{**p, "metrics": CONTEXT, "reference": " ".join(p["claims"])}
                for p in load_dataset(DATA / "context_probes.json")]
    return answers + contexts


def score_ours(judge: LLM, embed: Embedder, sample: dict, metrics: list[str]) -> dict[str, float | None]:
    scores, claims = {}, sample.get("claims")
    if "faithfulness" in metrics:
        result = score_sample(judge, embed, sample)
        scores, claims = result["scores"], result["reference_claims"]
    if "recall" in metrics:
        scores = {**scores, **score_context(judge, claims, sample["contexts"])["scores"]}
    return scores


def score_both(judges: dict[str, LLM], embed: Embedder, sample: dict) -> dict:
    metrics = sample.get("metrics", METRICS)
    return {**sample, "scores": {
        "ours": score_ours(judges["ours"], embed, sample, metrics),
        "ragas": score_with_ragas(judges["ragas"], embed, sample, metrics),
    }}


def run_pipeline(
    items: list[dict], docs: list[dict], retriever: Retriever, generator: LLM, judges: dict[str, LLM],
    embed: Embedder, k: int, workers: int,
) -> list[dict]:
    """Generate each answer ONCE, then let both libraries grade that same answer."""
    texts = {d["id"]: f"{d['title']}: {d['text']}" for d in docs}

    def answer_and_score(item: dict) -> dict:
        retrieved = retriever.retrieve(item["question"], k)
        contexts = [texts[doc_id] for doc_id in retrieved]
        answer = generate_answer(generator, item["question"], contexts)
        return score_both(judges, embed, {**item, "retrieved": retrieved, "contexts": contexts, "answer": answer})

    return run_all(items, answer_and_score, workers)


def agreement(rows: list[dict]) -> dict[str, dict]:
    """Per metric, over the rows where BOTH gave a score. Equal means can hide
    opposite mistakes, so the mean absolute gap per question matters more."""
    out = {}
    for m in METRICS:
        pairs = [(r["scores"]["ours"].get(m), r["scores"]["ragas"].get(m)) for r in rows if "error" not in r]
        both = [(a, b) for a, b in pairs if a is not None and b is not None]
        out[m] = {
            "n": len(both),
            "ours": mean(a for a, _ in both) if both else None,
            "ragas": mean(b for _, b in both) if both else None,
            "gap": mean(abs(a - b) for a, b in both) if both else None,
            "only_one": sum((a is None) != (b is None) for a, b in pairs),
        }
    return out


def as_expected(value: float | None, want: float | str) -> bool:
    """Answer probes expect a band ("high"), context probes an exact score."""
    if isinstance(want, str):
        return band(value) == want
    return value is not None and abs(value - want) < 0.01


def print_probes(rows: list[dict]) -> None:
    print("\nProbes: samples with a known score. `!` marks a wrong result.\n")
    print(f"{'probe':<19} | {'metric':<13} | {'expected':>8} | {'ours':>6} | {'ragas':>6}")
    print("-" * 66)
    passed, total = {"ours": 0, "ragas": 0}, 0
    for r in rows:
        if "error" in r:
            print(f"{r['id']:<19} | ERROR {r['error']}")
            continue
        for m in r["metrics"]:
            want, cells = r["expected"][m], []
            total += 1
            for who in passed:
                value = r["scores"][who][m]
                ok = as_expected(value, want)
                passed[who] += ok
                cells.append(f"{_fmt(value):>5}{' ' if ok else '!'}")
            print(f"{r['id']:<19} | {m:<13} | {want if isinstance(want, str) else _fmt(want):>8} | " + " | ".join(cells))
    print(f"\nas expected: ours {passed['ours']}/{total}, ragas {passed['ragas']}/{total}")


def print_pipeline(rows: list[dict], threshold: float = 0.25) -> None:
    print(f"\nOur metrics vs RAGAS on the same {len(rows)} answers\n")
    print(f"{'metric':<13} | {'ours':>5} | {'ragas':>5} | {'mean gap':>8} | {'n':>3} | scored by only one")
    print("-" * 68)
    for m, a in agreement(rows).items():
        print(f"{m:<13} | {_fmt(a['ours']):>5} | {_fmt(a['ragas']):>5} | {_fmt(a['gap']):>8} | {a['n']:>3} | {a['only_one']}")

    print(f"\nLook at these by hand (gap >= {threshold}, or scored by only one):")
    found = False
    for r in rows:
        if "error" in r:
            found = True
            print(f"  {r['qid']}: not scored, {r['error']}")
            continue
        for m in METRICS:
            a, b = r["scores"]["ours"][m], r["scores"]["ragas"][m]
            if a is None and b is None:
                continue
            if a is None or b is None or abs(a - b) >= threshold:
                found = True
                print(f"  {r['qid']} {m}: ours {_fmt(a)}, ragas {_fmt(b)} | {r['answer']}")
    if not found:
        print("  none")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare our metrics with RAGAS.")
    parser.add_argument("mode", choices=["probes", "pipeline"])
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="dense")
    parser.add_argument("--k", type=int, default=3, help="documents passed to the generator")
    parser.add_argument("--generator-model", default=DEFAULT_MODEL)
    parser.add_argument("--judge-model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="only the first N samples, for a cheap trial run")
    parser.add_argument("--workers", type=int, default=4, help="samples scored in parallel")
    parser.add_argument("--out", help="optional path to save JSON results")
    args = parser.parse_args()

    generator = ClaudeLLM(args.generator_model)
    # Same model and settings. Two objects only so that each one counts its own calls.
    judges = {"ours": ClaudeLLM(args.judge_model), "ragas": ClaudeLLM(args.judge_model)}
    model, lock = sentence_transformer_embedder(), Lock()

    def embed(texts):
        with lock:  # the local embedding model is shared by all worker threads
            return model(texts)

    try:
        if args.mode == "probes":
            rows = run_all(load_probes()[: args.limit], lambda s: score_both(judges, embed, s), args.workers)
            print_probes(rows)
        else:
            docs = load_dataset(DATA / "corpus.json")
            items = load_dataset(DATA / "eval_dataset.json")[: args.limit]
            retriever = build_retriever(args.retriever, docs, embed)
            rows = run_pipeline(items, docs, retriever, generator, judges, embed, args.k, args.workers)
            print_pipeline(rows)
    except TypeError as e:  # what the SDK raises when it finds no credentials
        if "authentication" not in str(e):
            raise
        raise SystemExit("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.") from None

    print()
    for role, llm in [("generator", generator), *judges.items()]:
        if llm.calls:
            print(f"{role:<9}: {llm.calls} calls, {llm.input_tokens} input + {llm.output_tokens} output tokens")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": vars(args), "agreement": agreement(rows), "rows": rows}, indent=2),
                       encoding="utf-8")
        print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
