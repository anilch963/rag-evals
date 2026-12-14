"""The real DeepEval code with a scripted judge: free, offline, deterministic."""

import pytest
from anthropic import transform_schema
from deepeval import assert_test
from deepeval.metrics import answer_relevancy, contextual_precision, contextual_recall, faithfulness
from deepeval.metrics.g_eval.schema import ReasonScore
from deepeval.telemetry.client import telemetry_opt_out

from rag_evals.deepeval_metrics import (
    ClaimCorrectness,
    DeepEvalJudge,
    answer_metrics,
    directness_metric,
    faithfulness_metric,
    relevancy_metric,
    retrieval_metrics,
    to_test_case,
)
from rag_evals.metrics.generation import Claims, Verdict, Verdicts

SAMPLE = {"qid": "q1", "question": "q?", "contexts": ["c1", "c2", "c3"], "answer": "a", "reference": "r"}
CASE = to_test_case(SAMPLE)


class Judge:
    """Extracts `claims` from any text and gives the same `verdicts` whenever asked."""

    model = "scripted"

    def __init__(self, verdicts, claims=("x",), rating=10):
        self.verdicts, self.claims, self.rating = verdicts, list(claims), rating
        self.calls = 0

    def text(self, prompt, system):
        return "free text"

    def structured(self, prompt, system, schema):
        self.calls += 1
        if schema is Claims:
            return Claims(claims=self.claims)
        if schema is Verdicts:  # ours
            return Verdicts(verdicts=[Verdict(claim_index=i, reason="r", supported=v == "yes")
                                      for i, v in enumerate(self.verdicts, 1)])
        if schema is ReasonScore:
            return ReasonScore(reason="because", score=self.rating)
        fields = {"verdicts": [{"verdict": v, "reason": "because"} for v in self.verdicts],
                  "claims": self.claims, "statements": self.claims, "truths": ["t"], "reason": "because"}
        return schema(**{name: fields[name] for name in schema.model_fields})


def score(metric):
    return metric.measure(CASE, _show_indicator=False)


def test_an_invented_claim_is_faithful_by_default():
    """The context neither confirms nor contradicts the claim. DeepEval's default lets it pass."""
    judge = Judge(["borderline"])
    default = faithfulness_metric(judge, penalize_ambiguous_claims=False)
    assert score(default) == 1.0 and default.is_successful()
    ours = faithfulness_metric(judge)
    assert score(ours) == 0.0 and not ours.is_successful()


def test_nothing_claimed_scores_perfectly():
    """Where we say "not applicable", DeepEval says 1.0, so refusals lift the average."""
    assert score(faithfulness_metric(Judge([], claims=[]))) == 1.0


def test_relevancy_is_a_share_of_statements_not_a_cosine():
    assert score(relevancy_metric(Judge(["yes", "no", "borderline", "no"]))) == 0.5


def test_context_metrics_use_the_formulas_of_branch_04():
    recall, precision = retrieval_metrics(Judge(["yes", "no", "yes"]))
    assert score(recall) == pytest.approx(2 / 3)
    assert score(precision) == pytest.approx((1 + 2 / 3) / 2)


def test_g_eval_rescales_0_to_10():
    assert score(directness_metric(Judge([], rating=7))) == pytest.approx(0.7)


def test_assert_test_passes_and_fails():
    assert_test(CASE, [faithfulness_metric(Judge(["yes"]))])
    with pytest.raises(AssertionError, match="Faithfulness.*score: 0.0, threshold: 0.8"):
        assert_test(CASE, [faithfulness_metric(Judge(["no"]))])


def test_our_metric_works_inside_deepeval():
    assert_test(CASE, [ClaimCorrectness(Judge(["yes"]))])
    with pytest.raises(AssertionError, match="Claim Correctness.*wrong or extra: \\['x'\\]"):
        assert_test(CASE, [ClaimCorrectness(Judge(["no"]))])


def test_full_suites_pass_with_a_happy_judge():
    judge = Judge(["yes"])
    assert_test(CASE, retrieval_metrics(judge))
    retrieval_calls = judge.calls
    assert_test(CASE, answer_metrics(judge))
    assert (retrieval_calls, judge.calls - retrieval_calls) == (4, 12)  # the numbers in the README


def test_judge_errors_fail_the_test():
    class Broken(Judge):
        def structured(self, *args):
            raise RuntimeError("judge is down")

    with pytest.raises(RuntimeError, match="judge is down"):
        assert_test(CASE, [faithfulness_metric(Broken([]))])


def test_judge_without_schema_returns_text():
    assert DeepEvalJudge(Judge([])).generate("p") == "free text"


def test_claude_accepts_the_deepeval_schemas():
    for module in (faithfulness, answer_relevancy, contextual_precision, contextual_recall):
        for name, schema in vars(module.schema).items():
            if name in ("Verdicts", "Truths", "Claims", "Statements") or name.endswith("ScoreReason"):
                assert transform_schema(schema)["properties"]


def test_telemetry_is_off():
    assert telemetry_opt_out()
