"""Checks for the dataset generator, with a scripted LLM: free, offline, deterministic."""

import re

import numpy as np
import pytest

from rag_evals.build_testset import by_group, describe, print_build, print_compare
from rag_evals.evaluate import DATA, load_dataset
from rag_evals.evaluate_generation import run_all
from rag_evals.llm import LLMError
from rag_evals.metrics.context import Attribution, Attributions
from rag_evals.metrics.generation import Claims
from rag_evals.synthetic import (
    Critique,
    Draft,
    Drafts,
    as_text,
    build,
    cheap_problem,
    find_duplicates,
    generate,
    label,
    pair_seeds,
    single_seeds,
    word_overlap,
)

DOCS = [
    {"id": "d1", "title": "Returns", "text": "Items can be sent back within 30 days."},
    {"id": "d2", "title": "Refunds", "text": "Items can be sent back within 30 days. Money arrives after a week."},
    {"id": "d3", "title": "Shipping", "text": "Parcels arrive in two days."},
]
TEXTS = {d["id"]: as_text(d) for d in DOCS}


class Fixed:
    def __init__(self, *ids):
        self.ids = list(ids)

    def retrieve(self, query, k=5):
        return self.ids[:k]


class ScriptedLLM:
    """Drafts come from `drafts`. A document supports a claim if it contains it."""

    def __init__(self, drafts=()):
        self.drafts, self.calls = list(drafts), 0

    def structured(self, prompt, system, schema):
        self.calls += 1
        if schema is Drafts:
            if "Parcels" in prompt:
                raise LLMError("refusal")
            return Drafts(drafts=self.drafts)
        if schema is Critique:
            return Critique(reason="because", standalone="it" not in prompt.split(), realistic=True)
        if schema is Claims:
            text = re.search(r"<text>(.*)</text>", prompt)[1]
            return Claims(claims=[c for c in text.split("; ") if c != "nothing"])
        docs = re.findall(r'<document index="(\d+)">(.*)</document>', prompt)
        claims = re.findall(r'<claim index="(\d+)">(.*)</claim>', prompt)
        return Attributions(attributions=[
            Attribution(claim_index=int(i), reason="r", document_indexes=[int(d) for d, t in docs if c in t]) for i, c in claims])


def different(texts):
    """Every text gets its own direction, unless it is identical."""
    vocabulary = {t: i for i, t in enumerate(dict.fromkeys(texts))}
    return np.array([np.eye(64)[vocabulary[t]] for t in texts])


def candidate(question="How long?", reference="30 days", sources=("d1",), style="expert", overlap=0.0):
    return {"question": question, "reference": reference, "sources": list(sources), "style": style, "overlap": overlap}


def test_seeds_cover_every_document_and_pair_up_neighbours():
    assert [s["sources"] for s in single_seeds(DOCS)] == [["d1"], ["d2"], ["d3"]]
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1]])
    assert [s["sources"] for s in pair_seeds(DOCS, lambda texts: vectors, 2)] == [["d1", "d2"], ["d2", "d3"]]


def test_generate_drops_styles_nobody_asked_for():
    llm = ScriptedLLM([Draft(style="expert", question=" a? ", answer="b"), Draft(style="multi_doc", question="c?", answer="d")])
    assert [c["question"] for c in generate(llm, single_seeds(DOCS)[0], TEXTS)] == ["a?"]


def test_word_overlap_ignores_stopwords():
    assert word_overlap("What is the return window?", "Our return policy") == 0.5
    assert word_overlap("What is the?", "anything") == 0.0


@pytest.mark.parametrize("question, style, overlap, problem", [
    ("How long can I wait?", "layperson", 0.2, None),
    ("How long can I wait?", "layperson", 0.8, "copies the wording"),
    ("How long can I wait?", "expert", 0.8, None),  # experts do use the same terms
    ("What does the document say?", "expert", 0.0, "refers to its source"),
    ("According to whom?", "expert", 0.0, "refers to its source"),
    ("Can I upload a document?", "expert", 0.0, None),
])
def test_cheap_checks(question, style, overlap, problem):
    found = cheap_problem(candidate(question, style=style, overlap=overlap))
    assert found is None if problem is None else found.startswith(problem)


def test_duplicates_point_to_the_first_one():
    assert find_duplicates([candidate("a"), candidate("b"), candidate("a"), candidate("a")], different) == {2: 0, 3: 0}
    assert find_duplicates([], different) == {}


def test_labels_include_other_documents_that_hold_the_answer():
    """d2 says the same as d1. Without this step a retriever that finds d2 is marked wrong."""
    result = label(ScriptedLLM(), candidate(), TEXTS, [Fixed("d2", "d3")])
    assert result["relevant"] == {"d1": 3, "d2": 2}


@pytest.mark.parametrize("reference, sources, problem", [
    ("90 days", ["d1"], "answer not supported"),            # the generator made it up
    ("30 days", ["d1", "d3"], "can be answered without"),   # not really a multi-document question
    ("nothing", ["d1"], "the answer states no facts"),
])
def test_label_rejects_bad_answers(reference, sources, problem):
    assert label(ScriptedLLM(), candidate(reference=reference, sources=sources), TEXTS, [])["problem"].startswith(problem)


def test_pipeline_keeps_good_ones_and_explains_the_rest(capsys):
    llm = ScriptedLLM([
        Draft(style="expert", question="How long do I have?", answer="30 days"),
        Draft(style="layperson", question="Can items be sent back within days?", answer="30 days"),
        Draft(style="expert", question="Is it long?", answer="30 days"),
    ])
    accepted, rejected = build(llm, DOCS, single_seeds(DOCS), [Fixed("d2")], different, run_all, workers=1)
    assert accepted == [{"qid": "s01", "question": "How long do I have?", "relevant": {"d1": 3, "d2": 2},
                         "reference": "30 days", "style": "expert", "overlap": 0.0}]
    reasons = " | ".join(r["problem"] for r in rejected)
    for reason in ["copies the wording", "repeats", "not standalone", "error: refusal"]:
        assert reason in reasons
    print_build(accepted, rejected)
    assert "Accepted 1" in capsys.readouterr().out


def test_sample_is_a_valid_dataset(capsys):
    docs, sample = load_dataset(DATA / "corpus.json"), load_dataset(DATA / "synthetic_sample.json")
    ids = {d["id"] for d in docs}
    assert len({i["qid"] for i in sample}) == len(sample)
    assert all(set(i["relevant"]) <= ids and i["reference"] for i in sample)
    assert all(cheap_problem(i) is None for i in sample)
    assert describe(sample, docs)["never_asked"] == []

    groups = by_group(load_dataset(DATA / "eval_dataset.json"), sample)
    print_compare(groups, docs, {"fixed": Fixed("doc_01")}, 5)
    assert "layperson" in capsys.readouterr().out
