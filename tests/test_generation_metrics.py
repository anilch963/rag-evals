"""Checks for the generation metrics, with a scripted judge instead of an LLM.

They prove the arithmetic and the error handling: free, offline, deterministic.
They cannot prove that a real judge gives sensible verdicts. That is what
`python -m rag_evals.evaluate_generation probes` is for.
"""

import json

import anthropic
import httpx2
import numpy as np
import pytest

from rag_evals.evaluate import DATA, load_dataset
from rag_evals.evaluate_generation import (
    METRICS,
    band,
    print_pipeline,
    print_probes,
    run_all,
    run_pipeline,
    score_sample,
    summarize,
)
from rag_evals.llm import ClaudeLLM, LLMError
from rag_evals.metrics.generation import (
    Claims,
    GuessedQuestions,
    Verdict,
    Verdicts,
    answer_correctness,
    answer_relevancy,
    check_claims,
    faithfulness,
)


class ScriptedLLM:
    """Returns the given replies in order, and fails if asked for more."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def structured(self, prompt, system, schema):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        assert isinstance(reply, schema)
        return reply

    def text(self, prompt, system):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def verdicts(*supported):
    return Verdicts(verdicts=[Verdict(claim_index=i, reason="r", supported=s) for i, s in enumerate(supported, 1)])


def ones(texts):
    return np.ones((len(texts), 2))


def test_faithfulness_is_the_supported_share():
    score = faithfulness(ScriptedLLM(verdicts(True, True, False)), ["a", "b", "c"], ["ctx"])
    assert score.value == pytest.approx(2 / 3)
    assert score.details["unsupported"] == [{"claim": "c", "reason": "r"}]


def test_faithfulness_is_undefined_without_claims():
    assert faithfulness(ScriptedLLM(), [], ["ctx"]).value is None  # and no judge call is spent


def test_verdicts_are_matched_by_index_not_position():
    judge = ScriptedLLM(Verdicts(verdicts=[
        Verdict(claim_index=2, reason="", supported=False),
        Verdict(claim_index=1, reason="", supported=True),
    ]))
    assert [v.supported for v in check_claims(judge, ["a", "b"], "src")] == [True, False]


@pytest.mark.parametrize("indexes", [[1], [1, 1], [1, 2, 3], [0, 1]])
def test_missing_or_extra_verdicts_are_an_error(indexes):
    reply = Verdicts(verdicts=[Verdict(claim_index=i, reason="", supported=True) for i in indexes])
    with pytest.raises(LLMError):
        check_claims(ScriptedLLM(reply), ["a", "b"], "src")


def test_correctness_is_f1():
    # answer: 2 of 2 claims backed -> P = 1.   reference: 1 of 3 covered -> R = 1/3.
    judge = ScriptedLLM(verdicts(True, True), verdicts(True, False, False))
    score = answer_correctness(judge, ["a", "b"], "answer", ["x", "y", "z"], "reference")
    assert score.value == pytest.approx(0.5)  # 2 * 1 * (1/3) / (1 + 1/3)
    assert score.details["missing"] == ["y", "z"]
    assert "<source>\nreference" in judge.prompts[0] and "<source>\nanswer" in judge.prompts[1]


def test_correctness_edge_cases():
    assert answer_correctness(ScriptedLLM(), [], "I don't know", ["x"], "ref").value == 0.0
    assert answer_correctness(ScriptedLLM(verdicts(False), verdicts(False)), ["a"], "a", ["x"], "x").value == 0.0


def test_relevancy_is_mean_cosine():
    vectors = {"real": (1, 0), "same": (5, 0), "unrelated": (0, 2)}
    judge = ScriptedLLM(GuessedQuestions(noncommittal=False, questions=["same", "unrelated"]))
    score = answer_relevancy(judge, lambda texts: np.array([vectors[t] for t in texts]), "real", "answer")
    assert score.value == pytest.approx((1 + 0) / 2)
    assert "real" not in judge.prompts[0]  # the judge must not see the real question


def test_relevancy_of_a_non_answer_is_zero():
    judge = ScriptedLLM(GuessedQuestions(noncommittal=True, questions=["q"]))
    assert answer_relevancy(judge, ones, "q", "I don't know").value == 0.0


JUDGED = [
    Claims(claims=["a"]), Claims(claims=["x"]),            # answer claims, reference claims
    verdicts(False),                                       # faithfulness
    GuessedQuestions(noncommittal=False, questions=["q"]),  # relevancy
    verdicts(True), verdicts(True),                        # correctness
]


def test_score_sample_and_probe_report(capsys):
    sample = {"id": "p", "question": "q", "answer": "a", "contexts": ["c"], "reference": "x",
              "expected": {"faithfulness": "low", "relevancy": "high", "correctness": "low"}}
    row = score_sample(ScriptedLLM(*JUDGED), ones, sample)
    assert row["scores"] == pytest.approx({"faithfulness": 0.0, "relevancy": 1.0, "correctness": 1.0})
    print_probes([row])
    out = capsys.readouterr().out
    assert "WANTED low" in out and "2/3 as expected" in out


def test_pipeline_generates_from_the_retrieved_docs(capsys):
    class Retriever:
        def retrieve(self, query, k):
            return ["d2", "d1"][:k]

    docs = [{"id": "d1", "title": "One", "text": "first"}, {"id": "d2", "title": "Two", "text": "second"}]
    items = [{"qid": "q1", "question": "q", "relevant": {"d2": 3}, "reference": "x"}]
    generator = ScriptedLLM("the answer")
    rows = run_pipeline(items, docs, Retriever(), generator, ScriptedLLM(*JUDGED), ones, k=1, workers=1)
    assert "Two: second" in generator.prompts[0] and "first" not in generator.prompts[0]
    assert rows[0]["answer"] == "the answer" and rows[0]["retrieved"] == ["d2"]
    print_pipeline(rows, summarize(rows))
    assert "hallucinated:   a" in capsys.readouterr().out


def test_failures_and_not_applicable_never_count_as_zero():
    def score(sample):
        if sample["id"] == "broken":
            raise LLMError("refusal")
        return {**sample, "scores": {"faithfulness": sample["f"], "relevancy": 1.0, "correctness": 1.0}}

    rows = run_all([{"id": "a", "f": 0.5}, {"id": "broken"}, {"id": "idk", "f": None}], score, workers=2)
    assert [r.get("error") for r in rows] == [None, "refusal", None]
    assert summarize(rows)["faithfulness"] == {"mean": 0.5, "n": 1}
    assert summarize(rows)["correctness"] == {"mean": 1.0, "n": 2}


def test_data_files_are_complete():
    assert all(item["reference"] for item in load_dataset(DATA / "eval_dataset.json"))
    for probe in load_dataset(DATA / "judge_probes.json"):
        assert set(probe["expected"]) == set(METRICS)
        assert set(probe["expected"].values()) <= {"high", "mid", "low", "n/a"}
    assert [band(v) for v in (0.9, 0.55, 0.2, None)] == ["high", "mid", "low", "n/a"]


# --- The Claude client, against a fake HTTP server ------------------------------

def claude(text, stop_reason="end_turn"):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "msg", "type": "message", "role": "assistant", "model": "m", "stop_reason": stop_reason,
            "stop_sequence": None, "content": [{"type": "text", "text": text}] if text else [],
            "usage": {"input_tokens": 7, "output_tokens": 3},
        })

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(respond))
    return ClaudeLLM(client=anthropic.Anthropic(api_key="test", http_client=http)), requests


def test_claude_structured_output():
    llm, requests = claude('{"claims": ["a"]}')
    assert llm.structured("p", "s", Claims).claims == ["a"]
    assert requests[0]["output_config"]["effort"] == "medium"
    assert requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert (llm.calls, llm.input_tokens, llm.output_tokens) == (1, 7, 3)


@pytest.mark.parametrize("text, stop_reason", [("", "refusal"), ('{"claims": ["a', "max_tokens")])
def test_claude_refusal_or_truncation_raises(text, stop_reason):
    with pytest.raises(LLMError):
        claude(text, stop_reason)[0].structured("p", "s", Claims)
    with pytest.raises(LLMError):
        claude(text, stop_reason)[0].text("p", "s")
