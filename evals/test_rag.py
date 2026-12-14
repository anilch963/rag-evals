"""One test per question and per half of the pipeline, so a red test names the broken part."""

import pytest
from deepeval import assert_test

from rag_evals.deepeval_metrics import answer_metrics, retrieval_metrics, to_test_case
from rag_evals.evaluate import DATA, load_dataset

every_question = pytest.mark.parametrize("item", load_dataset(DATA / "eval_dataset.json"), ids=lambda i: i["qid"])


@every_question
def test_retrieval(judge, rag, item):
    assert_test(to_test_case(rag(item)), retrieval_metrics(judge))


@every_question
def test_answer(judge, rag, item):
    assert_test(to_test_case(rag(item)), answer_metrics(judge))
