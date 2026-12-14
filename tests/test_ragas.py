"""Our metrics next to the real RAGAS code, with a scripted judge: free, offline, deterministic.

Both libraries receive the same verdicts here, so any difference is in the arithmetic.
"""

import importlib

import numpy as np
import pytest
from anthropic import transform_schema
from ragas.metrics.collections import AnswerCorrectness
from ragas.metrics.collections.answer_correctness.util import ClassificationWithReason
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceOutput
from ragas.metrics.collections.context_precision.util import ContextPrecisionOutput
from ragas.metrics.collections.context_recall.util import ContextRecallOutput
from ragas.metrics.collections.faithfulness.util import NLIStatementOutput

from rag_evals.evaluate_ragas import METRICS, agreement, load_probes, print_pipeline, print_probes, run_pipeline, score_both
from rag_evals.llm import LLMError
from rag_evals.metrics.context import Attribution, context_precision, context_recall
from rag_evals.metrics.generation import Claims, GuessedQuestions, Verdict, Verdicts, answer_correctness, faithfulness
from rag_evals.ragas_metrics import RagasEmbedding, RagasJudge, score_with_ragas

SAMPLE = {"question": "q?", "contexts": ["c1", "c2", "c3"], "answer": "a", "reference": "r"}


def embed(texts):
    return np.array([[1.0, 0.0] if t in ("q?", "same") else [0.6, 0.8] for t in texts])


def statements(*texts):
    """RAGAS defines this class once per metric, so build whichever one is asked for."""
    return lambda schema: schema(statements=list(texts))


def verdicts(*flags):
    return NLIStatementOutput(statements=[{"statement": "s", "reason": "r", "verdict": f} for f in flags])


def classified(tp, fp, fn):
    return ClassificationWithReason(**{k: [{"statement": "s", "reason": "r"}] * n for k, n in [("TP", tp), ("FP", fp), ("FN", fn)]})


class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def structured(self, prompt, system, schema):
        self.calls += 1
        reply = self.replies.pop(0)
        reply = reply(schema) if callable(reply) else reply
        assert isinstance(reply, schema)
        return reply


def ragas(metric, *replies, **changes):
    return score_with_ragas(Scripted(*replies), embed, {**SAMPLE, **changes}, [metric])[metric]


def our_verdicts(*flags):
    return Verdicts(verdicts=[Verdict(claim_index=i, reason="r", supported=f) for i, f in enumerate(flags, 1)])


# --- Where both agree -----------------------------------------------------------

def test_faithfulness_is_the_same_formula():
    ours = faithfulness(Scripted(our_verdicts(True, False, True)), ["a", "b", "c"], ["ctx"]).value
    assert ragas("faithfulness", statements("a", "b", "c"), verdicts(1, 0, 1)) == pytest.approx(ours) == pytest.approx(2 / 3)


def test_context_metrics_are_the_same_formulas():
    grid = [Attribution(claim_index=1, reason="r", document_indexes=[1, 3]), Attribution(claim_index=2, reason="r", document_indexes=[])]
    recall = ContextRecallOutput(classifications=[{"statement": "s", "reason": "r", "attributed": a} for a in (1, 0)])
    assert ragas("recall", recall) == pytest.approx(context_recall(["a", "b"], grid).value) == 0.5
    per_doc = [ContextPrecisionOutput(reason="r", verdict=v) for v in (1, 0, 1)]
    assert ragas("precision", *per_doc) == pytest.approx(context_precision(grid, 3).value) == pytest.approx(5 / 6)


def test_relevancy_is_mean_cosine():
    guesses = [AnswerRelevanceOutput(question=q, noncommittal=0) for q in ("same", "same", "other")]
    assert ragas("relevancy", *guesses) == pytest.approx((1 + 1 + 0.6) / 3)


# --- Where they differ ----------------------------------------------------------

def test_one_merged_claim_changes_correctness():
    """The answer says in one sentence what the reference says in two. We ask in both
    directions, RAGAS counts one list of TP/FP/FN, so it uses the same TP on both sides."""
    ours = answer_correctness(Scripted(our_verdicts(True), our_verdicts(True, False, True)), ["ab"], "a", ["a", "b", "c"], "r")
    assert ours.value == pytest.approx(0.8)                                             # P 1/1, R 2/3
    assert ragas("correctness", statements("ab"), statements("a", "b", "c"), classified(1, 0, 1)) == pytest.approx(2 / 3)  # P 1/1, R 1/2


def test_an_answer_without_statements_is_perfectly_correct_for_ragas():
    """If the judge extracts nothing from "I don't know", RAGAS gives 1.0 and we give 0.0."""
    assert ragas("correctness", statements(), statements("fact")) == 1.0
    assert answer_correctness(Scripted(), [], "I don't know.", ["fact"], "r").value == 0.0


def test_default_correctness_rewards_similar_wording():
    """Every claim is wrong, but "14 days" reads like "30 days", so the default is not 0."""
    metric = AnswerCorrectness(
        llm=RagasJudge(Scripted(statements("14 days"), statements("30 days"), classified(0, 1, 1))),
        embeddings=RagasEmbedding(lambda texts: np.array([[1.0, 0.0]])),
    )
    assert metric.score(user_input="q", response="14 days", reference="30 days").value == pytest.approx(0.25)
    assert ragas("correctness", statements("14 days"), statements("30 days"), classified(0, 1, 1)) == 0.0


def test_ragas_does_not_notice_a_skipped_claim():
    assert ragas("faithfulness", statements("a", "b", "c"), verdicts(1, 1)) == 1.0
    with pytest.raises(LLMError):
        faithfulness(Scripted(our_verdicts(True, True)), ["a", "b", "c"], ["ctx"])


# --- The adapter ----------------------------------------------------------------

def test_not_applicable_is_none_and_free():
    judge = Scripted()
    assert set(score_with_ragas(judge, embed, {**SAMPLE, "contexts": []}, ["faithfulness", "recall", "precision"]).values()) == {None}
    assert judge.calls == 0
    assert ragas("faithfulness", statements()) is None  # RAGAS says NaN, which would poison every mean


def test_bad_input_is_an_error_not_a_crash():
    with pytest.raises(LLMError, match="relevancy"):
        ragas("relevancy", answer="")


def test_claude_accepts_the_ragas_schemas():
    for name in ["faithfulness", "answer_relevancy", "answer_correctness", "context_recall", "context_precision"]:
        util = importlib.import_module(f"ragas.metrics.collections.{name}.util")
        for key, schema in vars(util).items():
            if key.endswith("Output") or key == "ClassificationWithReason":
                assert transform_schema(schema)["properties"]


# --- The comparison -------------------------------------------------------------

class YesJudge:
    """Approves everything, for either library."""

    def __init__(self):
        self.calls = 0

    def text(self, prompt, system):
        return "an answer"

    def structured(self, prompt, system, schema):
        self.calls += 1
        n = prompt.count("<claim index=")
        if schema is Claims:
            return Claims(claims=["x"])
        if schema is Verdicts:
            return our_verdicts(*[True] * n)
        if schema is GuessedQuestions:
            return GuessedQuestions(noncommittal=False, questions=["same"] * 3)
        if schema.__name__ == "Attributions":
            return schema(attributions=[Attribution(claim_index=i + 1, reason="r", document_indexes=[1]) for i in range(n)])
        return {
            "StatementGeneratorOutput": statements("x"),
            "NLIStatementOutput": lambda s: verdicts(1),
            "ClassificationWithReason": lambda s: classified(1, 0, 0),
            "AnswerRelevanceOutput": lambda s: s(question="same", noncommittal=0),
            "ContextRecallOutput": lambda s: s(classifications=[{"statement": "x", "reason": "r", "attributed": 1}]),
            "ContextPrecisionOutput": lambda s: s(reason="r", verdict=1),
        }[schema.__name__](schema)


class FirstThree:
    def retrieve(self, query, k=5):
        return ["d1", "d2", "d3"][:k]


def test_pipeline_grades_one_answer_twice(capsys):
    docs = [{"id": f"d{i}", "title": "t", "text": "x"} for i in (1, 2, 3)]
    judges = {"ours": YesJudge(), "ragas": YesJudge()}
    rows = run_pipeline([{"qid": "q1", "question": "q?", "reference": "r"}], docs, FirstThree(), YesJudge(), judges, embed, 3, 1)
    assert rows[0]["scores"]["ours"] == pytest.approx(dict.fromkeys(METRICS, 1.0))
    assert rows[0]["scores"]["ragas"] == pytest.approx(dict.fromkeys(METRICS, 1.0))
    assert (judges["ours"].calls, judges["ragas"].calls) == (7, 12)  # the numbers in the README
    print_pipeline(rows)
    assert "none" in capsys.readouterr().out


def test_agreement_reports_the_gap_not_just_the_means():
    def row(a, b):
        return {"scores": {"ours": dict.fromkeys(METRICS, a), "ragas": dict.fromkeys(METRICS, b)}}

    result = agreement([row(1.0, 0.0), row(0.0, 1.0), row(None, 1.0), {"error": "x"}])["recall"]
    assert result == {"n": 2, "ours": 0.5, "ragas": 0.5, "gap": 1.0, "only_one": 1}


def test_probes_run_through_both(capsys):
    rows = [score_both({"ours": YesJudge(), "ragas": YesJudge()}, embed, p) for p in load_probes()]
    print_probes(rows)
    out = capsys.readouterr().out
    assert len(rows) == 12 and "/29" in out
    assert "!" in out  # a judge that approves everything must fail some probes
