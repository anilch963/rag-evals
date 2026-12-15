"""Hand-computed checks for the agreement statistics."""

import pytest

from rag_evals.metrics.agreement import agreement, bootstrap, catch_rate, cohen_kappa, confusion, majority, shared


def labels(text):
    """labels("yyn") == {"0": True, "1": True, "2": False}"""
    return {str(i): c == "y" for i, c in enumerate(text)}


def test_only_items_labelled_by_both_count():
    assert shared({"a": True, "b": True}, {"b": False, "c": True}) == ["b"]
    assert agreement({"a": True}, {"b": True}) is None


def test_kappa_by_hand():
    # Observed 6/8. Both say yes 4/8 times, so chance agreement is 0.5*0.5 + 0.5*0.5 = 0.5.
    a, b = labels("yyyynnnn"), labels("yyynynnn")
    assert agreement(a, b) == 0.75
    assert cohen_kappa(a, b) == pytest.approx((0.75 - 0.5) / (1 - 0.5))


def test_always_yes_looks_good_on_agreement_only():
    """9 of 10 claims are supported. Saying yes every time agrees 90%, but kappa is 0."""
    human, lazy = labels("yyyyyyyyyn"), labels("yyyyyyyyyy")
    assert agreement(lazy, human) == 0.9
    assert cohen_kappa(lazy, human) == 0
    assert catch_rate(lazy, human) == 0


def test_kappa_extremes():
    assert cohen_kappa(labels("yn"), labels("yn")) == 1
    assert cohen_kappa(labels("yn"), labels("ny")) == -1
    assert cohen_kappa(labels("yy"), labels("yy")) is None  # one label only: undefined


def test_confusion_and_catch_rate():
    judge, human = labels("ynyn"), labels("yynn")
    assert confusion(judge, human) == {"caught": 1, "missed": 1, "false_alarm": 1, "both_supported": 1}
    assert catch_rate(judge, human) == 0.5
    assert catch_rate(labels("y"), labels("y")) is None  # nothing to catch


def test_bootstrap_is_wide_on_few_items_and_repeatable():
    a, b = labels("yyyynnnnyn"), labels("yyynynnnny")
    low, high = bootstrap(cohen_kappa, a, b)
    assert low < cohen_kappa(a, b) < high and high - low > 0.5
    assert bootstrap(cohen_kappa, a, b) == (low, high)
    assert bootstrap(agreement, labels("yn"), labels("yn")) == (1, 1)
    assert bootstrap(agreement, {}, {}) is None


def test_majority_drops_ties():
    votes = {"x": labels("yyn"), "y": labels("yn"), "z": labels("nnn")}
    # item 0: yes, yes, no. Item 1: yes, no, no. Item 2: no, no (only two votes).
    assert majority(votes) == {"0": True, "1": False, "2": False}
    assert majority({"x": labels("y"), "y": labels("n")}) == {}
