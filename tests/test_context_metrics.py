"""Checks for the context metrics, with a scripted judge: free, offline, deterministic."""

import re

import pytest

from rag_evals.evaluate import DATA, load_dataset
from rag_evals.evaluate_context import (
    compare_contexts,
    label_disagreements,
    print_comparison,
    print_probes,
    score_context,
    score_ids,
)
from rag_evals.llm import LLMError
from rag_evals.metrics.context import Attribution, Attributions, attribute_claims, context_precision, context_recall
from rag_evals.metrics.generation import Claims


def grid(*docs_per_claim):
    """grid([1, 3], []) means: claim 1 is supported by docs 1 and 3, claim 2 by none."""
    return [Attribution(claim_index=i, reason="r", document_indexes=d) for i, d in enumerate(docs_per_claim, 1)]


class FixedJudge:
    def __init__(self, reply):
        self.reply = reply

    def structured(self, prompt, system, schema):
        return self.reply


class WordJudge:
    """A document supports a claim if it contains it. Each sentence is a claim."""

    def structured(self, prompt, system, schema):
        if schema is Claims:
            text = re.search(r"<text>(.*)</text>", prompt)[1]
            if text == "unscorable":
                raise LLMError("refusal")
            return Claims(claims=[s.strip() for s in text.split(".") if s.strip()])
        docs = re.findall(r"<document index=\"(\d+)\">(.*)</document>", prompt)
        claims = re.findall(r"<claim index=\"(\d+)\">(.*)</claim>", prompt)
        return Attributions(attributions=[
            Attribution(claim_index=int(i), reason="r", document_indexes=[int(d) for d, text in docs if claim in text])
            for i, claim in claims
        ])


def test_recall_is_the_share_of_claims_found():
    score = context_recall(["a", "b", "c"], grid([1], [], [1, 2]))
    assert score.value == pytest.approx(2 / 3)
    assert score.details["missing"] == ["b"]


def test_precision_is_rank_aware():
    # Useful docs at ranks 1 and 3: (1/1 + 2/3) / 2
    score = context_precision(grid([1], [3]), num_contexts=3)
    assert score.value == pytest.approx((1 + 2 / 3) / 2)
    assert score.details["useful"] == [1, 3]
    assert context_precision(grid([3]), num_contexts=3).value == pytest.approx(1 / 3)


def test_precision_ignores_noise_below_the_last_useful_doc():
    assert context_precision(grid([1]), num_contexts=1).value == 1.0
    assert context_precision(grid([1]), num_contexts=10).value == 1.0  # the blind spot


def test_useless_context_is_zero_but_no_context_is_not_applicable():
    assert context_precision(grid([], []), num_contexts=3).value == 0.0
    empty = score_context(FixedJudge(None), ["a"], [])  # no judge call needed
    assert empty["scores"] == {"recall": 0.0, "precision": None}


def test_attributions_are_matched_by_claim_index():
    reply = Attributions(attributions=list(reversed(grid([1], [2]))))
    assert [a.document_indexes for a in attribute_claims(FixedJudge(reply), ["a", "b"], ["x", "y"])] == [[1], [2]]


@pytest.mark.parametrize("reply", [grid([1]), grid([1], [1], [1]), grid([1], [3]), grid([1], [0])])
def test_wrong_claim_or_document_indexes_are_an_error(reply):
    with pytest.raises(LLMError):
        attribute_claims(FixedJudge(Attributions(attributions=reply)), ["a", "b"], ["x", "y"])


def test_reference_without_claims_is_an_error():
    with pytest.raises(LLMError):
        attribute_claims(FixedJudge(None), [], ["x"])


def test_id_scores_use_the_same_formula():
    # A and C are relevant and retrieved at ranks 1 and 3; F was never retrieved.
    scores = score_ids(["A", "B", "C"], {"A": 3, "C": 1, "F": 2}, k=3)
    assert scores == pytest.approx({"id_recall": 2 / 3, "id_precision": (1 + 2 / 3) / 2})
    assert score_ids(["B"], {"A": 3}, k=3) == {"id_recall": 0.0, "id_precision": 0.0}
    assert score_ids([], {"A": 3}, k=3) == {"id_recall": 0.0, "id_precision": None}


def test_compare_contexts_end_to_end(capsys):
    class Fixed:
        def __init__(self, ids):
            self.ids = ids

        def retrieve(self, query, k):
            return self.ids[:k]

    docs = [{"id": "d1", "title": "t", "text": "cats purr"}, {"id": "d2", "title": "t", "text": "dogs bark"},
            {"id": "d3", "title": "t", "text": "noise"}]
    items = [
        {"qid": "q1", "question": "q", "relevant": {"d1": 3, "d3": 1}, "reference": "cats purr. dogs bark."},
        {"qid": "q2", "question": "q", "relevant": {"d1": 3}, "reference": "unscorable"},
    ]
    results = compare_contexts(items, docs, {"good": Fixed(["d1", "d2", "d3"]), "empty": Fixed([])}, WordJudge(), 3, 2)

    good, empty = results["good"][0], results["empty"][0]
    assert good["scores"] == pytest.approx(
        {"recall": 1.0, "precision": 1.0, "id_recall": 1.0, "id_precision": (1 + 2 / 3) / 2})
    assert empty["scores"] == {"recall": 0.0, "precision": None, "id_recall": 0.0, "id_precision": None}
    assert results["good"][1]["error"] == results["empty"][1]["error"] == "refusal"
    assert label_disagreements(results) == {"useful_unlabelled": ["q1/d2"], "labelled_unused": ["q1/d3 (grade 1)"]}

    print_comparison(results, 3)
    out = capsys.readouterr().out
    assert "missing: cats purr" in out and "q2: not scored, refusal" in out and "2 of 3 retrieved" in out


def test_probes_expect_the_right_arithmetic(capsys):
    """Feed the intended attributions in, and check that `expected` follows from them."""
    intended = {
        "perfect": grid([1], [1]), "split_evidence": grid([1], [2]), "incomplete": grid([1], []),
        "buried": grid([3]), "noise_after": grid([1]), "contradiction": grid([]),
        "judge_knows_better": grid([]),
    }
    probes = load_dataset(DATA / "context_probes.json")
    assert {p["id"] for p in probes} == set(intended)
    rows = [{**p, **score_context(FixedJudge(Attributions(attributions=intended[p["id"]])), p["claims"], p["contexts"])}
            for p in probes]
    print_probes(rows)
    assert "14/14 as expected" in capsys.readouterr().out
