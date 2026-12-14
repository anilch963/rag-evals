"""Shared setup for the live evals. Everything is created once per run."""

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # DeepEval reports usage from a pytest plugin

import pytest

from rag_evals.dense import sentence_transformer_embedder
from rag_evals.evaluate import DATA, load_dataset
from rag_evals.evaluate_generation import build_retriever
from rag_evals.generator import generate_answer
from rag_evals.llm import ClaudeLLM


@pytest.fixture(scope="session")
def judge():
    llm = ClaudeLLM()
    try:
        llm.text("Reply with: ok", "Be brief.")
    except TypeError as e:  # what the SDK raises when it finds no credentials
        if "authentication" not in str(e):
            raise
        # Stop instead of skip: evals that did not run must never look green.
        pytest.exit("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.", returncode=2)
    yield llm
    print(f"\n{llm.model}: {llm.calls} calls, {llm.input_tokens} input + {llm.output_tokens} output tokens")


@pytest.fixture(scope="session")
def rag(judge):
    """The system under test: answer a dataset item, at most once per run."""
    docs = load_dataset(DATA / "corpus.json")
    texts = {d["id"]: f"{d['title']}: {d['text']}" for d in docs}
    retriever = build_retriever("dense", docs, sentence_transformer_embedder())
    cache = {}

    def run(item: dict) -> dict:
        if item["qid"] not in cache:
            contexts = [texts[doc_id] for doc_id in retriever.retrieve(item["question"], 3)]
            cache[item["qid"]] = {**item, "contexts": contexts, "answer": generate_answer(judge, item["question"], contexts)}
        return cache[item["qid"]]

    return run
