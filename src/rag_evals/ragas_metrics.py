"""The same five metrics, computed by the RAGAS library.

RAGAS gets OUR judge and OUR embedding model through two small adapters. With
the judge fixed, a difference in scores comes from the method: the prompts, the
number of calls and the arithmetic.
"""

from __future__ import annotations

import asyncio
import math
import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # RAGAS sends usage analytics unless told not to

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from .llm import LLM, LLMError
from .metrics.generation import Embedder

GENERATION = ["faithfulness", "relevancy", "correctness"]
CONTEXT = ["recall", "precision"]

# RAGAS puts its instructions and examples in the prompt, so the system prompt stays neutral.
SYSTEM = "Follow the instructions in the message exactly."


class RagasJudge(InstructorBaseRagasLLM):
    """Lets RAGAS call any `LLM` from llm.py."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def generate(self, prompt, response_model):
        return self.llm.structured(prompt, SYSTEM, response_model)

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


class RagasEmbedding(BaseRagasEmbedding):
    """Lets RAGAS use our embedding function."""

    def __init__(self, embed: Embedder):
        super().__init__()
        self.embed = embed

    def embed_text(self, text, **kwargs):
        return [float(x) for x in self.embed([text])[0]]

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


def score_with_ragas(
    judge: LLM, embed: Embedder, sample: dict, metrics: list[str] = GENERATION + CONTEXT
) -> dict[str, float | None]:
    """Score one {question, contexts, answer, reference}. None means "not applicable", as in our metrics."""
    llm, embeddings = RagasJudge(judge), RagasEmbedding(embed)
    question = {"user_input": sample["question"]}
    answer = {"response": sample.get("answer")}
    contexts = {"retrieved_contexts": sample["contexts"]}
    reference = {"reference": sample["reference"]}

    runs = {
        "faithfulness": lambda: Faithfulness(llm=llm).ascore(**question, **answer, **contexts),
        "relevancy": lambda: AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(**question, **answer),
        # RAGAS' default is 0.75 * claim F1 + 0.25 * embedding similarity. We only keep
        # the F1, because that is what our answer_correctness measures.
        "correctness": lambda: AnswerCorrectness(llm=llm, weights=[1.0, 0.0]).ascore(**question, **answer, **reference),
        "recall": lambda: ContextRecall(llm=llm).ascore(**question, **contexts, **reference),
        "precision": lambda: ContextPrecision(llm=llm).ascore(**question, **contexts, **reference),
    }
    scores: dict[str, float | None] = {}
    for name in metrics:
        if not sample["contexts"] and name in ("faithfulness", "recall", "precision"):
            scores[name] = None  # RAGAS refuses to score an empty context
            continue
        try:
            value = asyncio.run(runs[name]()).value
        except ValueError as e:  # RAGAS rejects empty input this way
            raise LLMError(f"ragas {name}: {e}") from e
        scores[name] = None if math.isnan(value) else value
    return scores
