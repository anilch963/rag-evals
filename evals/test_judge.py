"""Test the tests: known bad answers must FAIL. Run this before test_rag.py."""

import pytest

from rag_evals.deepeval_metrics import ClaimCorrectness, faithfulness_metric, relevancy_metric, to_test_case
from rag_evals.evaluate import DATA, load_dataset

METRICS = {"faithfulness": faithfulness_metric, "relevancy": relevancy_metric, "correctness": ClaimCorrectness}
PROBES = load_dataset(DATA / "judge_probes.json")


@pytest.mark.parametrize("name", METRICS)
@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p["id"])
def test_metric_reacts_to_a_known_flaw(judge, probe, name):
    expected = probe["expected"][name]
    if expected == "n/a":
        pytest.skip("the metric does not apply to this answer")
    metric = METRICS[name](judge)
    metric.measure(to_test_case(probe))
    assert metric.is_successful() == (expected == "high"), f"{probe['why']}: scored {metric.score}, {metric.reason}"
