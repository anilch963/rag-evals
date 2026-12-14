"""DeepEval: metrics that pass or fail, so RAG quality can be tested with pytest.

Branches 03-05 produced scores. A DeepEval metric is a score plus a THRESHOLD, and
`assert_test` turns a missed threshold into a failing test.
"""

from __future__ import annotations

import asyncio
import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")  # DeepEval sends usage analytics unless told not to

from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams

from .llm import DEFAULT_MODEL, LLM
from .metrics.generation import answer_correctness, extract_claims

SYSTEM = "Follow the instructions in the message exactly."

# Starting points, not truths: run the evals a few times, then set each one a
# little below what a version you are happy with scores.
THRESHOLDS = {"faithfulness": 0.8, "relevancy": 0.7, "correctness": 0.5, "recall": 0.8, "precision": 0.5, "directness": 0.6}


class DeepEvalJudge(DeepEvalBaseLLM):
    """Lets DeepEval call any `LLM` from llm.py, so all branches share one judge."""

    def __init__(self, llm: LLM):
        self.llm = llm
        super().__init__(getattr(llm, "model", DEFAULT_MODEL))

    def load_model(self):
        return self.llm

    def get_model_name(self):
        return self.name

    def generate(self, prompt, schema=None):
        if schema is None:
            return self.llm.text(prompt, SYSTEM)
        return self.llm.structured(prompt, SYSTEM, schema)

    async def a_generate(self, prompt, schema=None):
        # A thread, so that several metrics can wait for the API at the same time.
        return await asyncio.to_thread(self.generate, prompt, schema)


class ClaimCorrectness(BaseMetric):
    """Our own answer_correctness from Branch 03 as a DeepEval metric.

    DeepEval has no claim-based correctness metric. Subclassing BaseMetric is all it
    takes to use your own: compute a score, set a reason, compare with the threshold.
    """

    def __init__(self, judge: LLM, threshold: float = THRESHOLDS["correctness"]):
        self.judge = judge
        self.threshold = threshold

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        question, answer, reference = test_case.input, test_case.actual_output, test_case.expected_output
        result = answer_correctness(
            self.judge, extract_claims(self.judge, question, answer), answer,
            extract_claims(self.judge, question, reference), reference,
        )
        wrong = [u["claim"] for u in result.details["wrong_or_extra"]]
        self.reason = f"wrong or extra: {wrong or 'none'}; missing: {result.details['missing'] or 'none'}"
        self.score = result.value
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return await asyncio.to_thread(self.measure, test_case)

    @property
    def __name__(self):
        return "Claim Correctness"


def faithfulness_metric(judge: LLM, **kwargs) -> FaithfulnessMetric:
    """By default DeepEval only fails claims that CONTRADICT the context. A claim that
    the context never mentions passes, and that is the most common hallucination.
    `penalize_ambiguous_claims` gives the meaning used in Branch 03: not supported = fail."""
    return FaithfulnessMetric(
        THRESHOLDS["faithfulness"], model=DeepEvalJudge(judge), **{"penalize_ambiguous_claims": True, **kwargs}
    )


def relevancy_metric(judge: LLM) -> AnswerRelevancyMetric:
    return AnswerRelevancyMetric(THRESHOLDS["relevancy"], model=DeepEvalJudge(judge))


def directness_metric(judge: LLM) -> GEval:
    """G-Eval grades against criteria in plain English. Use it for qualities that cannot
    be split into claims, such as style. It is a 0-10 rating, so it is less stable than
    yes/no verdicts. Writing the steps yourself avoids a call that would invent them."""
    return GEval(
        name="Directness",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            "Check that the first sentence of the actual output already answers the input.",
            "Deduct points for filler, for repeating the question and for mentioning 'the documents' or 'the context'.",
            "Do not judge whether the answer is correct. Other metrics do that.",
        ],
        model=DeepEvalJudge(judge),
        threshold=THRESHOLDS["directness"],
    )


def answer_metrics(judge: LLM) -> list[BaseMetric]:
    """Tests the generator."""
    return [faithfulness_metric(judge), relevancy_metric(judge), ClaimCorrectness(judge), directness_metric(judge)]


def retrieval_metrics(judge: LLM) -> list[BaseMetric]:
    """Tests the retriever."""
    model = DeepEvalJudge(judge)
    return [
        ContextualRecallMetric(THRESHOLDS["recall"], model=model),
        ContextualPrecisionMetric(THRESHOLDS["precision"], model=model),
    ]


def to_test_case(sample: dict) -> LLMTestCase:
    """Our field names -> DeepEval's field names."""
    return LLMTestCase(
        name=sample.get("qid") or sample.get("id"),
        input=sample["question"],
        actual_output=sample["answer"],
        expected_output=sample["reference"],
        retrieval_context=sample["contexts"],
    )
