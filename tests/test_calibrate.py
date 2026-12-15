"""Checks for the calibration workflow, with a scripted judge and scripted keyboard input."""

import json

import pytest

from rag_evals.calibrate import (
    PROMPTS,
    disagreements,
    judge_items,
    label,
    load_folder,
    load_items,
    print_report,
    report,
    self_agreement,
)
from rag_evals.llm import LLMError
from rag_evals.metrics.generation import Verdict, Verdicts

ITEMS = [
    {"id": "c1", "source_id": "s1", "source": "Returns within 30 days.", "claim": "30 days", "category": "paraphrase"},
    {"id": "c2", "source_id": "s1", "source": "Returns within 30 days.", "claim": "free shipping", "category": "not mentioned"},
    {"id": "c3", "source_id": "s2", "source": "Founded in 2009.", "claim": "founded in 2009", "category": "paraphrase"},
]


class Judge:
    """Supports every claim, except the words in `doubts`. Fails on sources in `broken`."""

    def __init__(self, doubts=(), broken=()):
        self.doubts, self.broken, self.systems = doubts, broken, []

    def structured(self, prompt, system, schema):
        self.systems.append(system)
        if any(b in prompt for b in self.broken):
            raise LLMError("refusal")
        claims = [line.split(">")[1].split("<")[0] for line in prompt.splitlines() if line.startswith("<claim ")]
        return Verdicts(verdicts=[Verdict(claim_index=i, reason="r", supported=not any(d in c for d in self.doubts))
                                  for i, c in enumerate(claims, 1)])


def test_the_set_is_well_formed():
    items = load_items()
    assert len(items) == 40 and len({i["id"] for i in items}) == 40
    assert len({i["source_id"] for i in items}) == 10
    assert all("label" not in i and "supported" not in i for i in items)  # no answer key: the labels are yours


def test_label_saves_skips_and_resumes(tmp_path):
    keys = iter(["y", "maybe", "n", "s", "q"])
    first = label("me", ITEMS, lambda _: next(keys), tmp_path)
    assert len(first) == 2 and set(first.values()) == {True, False}  # "maybe" is asked again, "s" is not stored
    assert json.loads((tmp_path / "me.json").read_text()) == first

    keys = iter(["y", "y"])
    assert label("me", ITEMS, lambda _: next(keys), tmp_path).keys() == {"c1", "c2", "c3"}


def test_labelling_order_differs_per_person(tmp_path):
    many = [{**ITEMS[0], "id": f"c{i:02}"} for i in range(20)]
    first = {}
    for name in ["ann", "bob"]:
        keys = iter(["y", "q"])
        first[name] = list(label(name, many, lambda _: next(keys), tmp_path))
    assert first["ann"] != first["bob"]


def test_judge_groups_claims_by_source_and_skips_failures(capsys):
    judge = Judge(doubts=["free"], broken=["2009"])
    assert judge_items(judge, ITEMS, PROMPTS["naive"], workers=1) == {"c1": True, "c2": False}
    assert judge.systems == [PROMPTS["naive"]] * 2  # one call per source
    assert "no verdicts for sources ['s2']" in capsys.readouterr().out


def test_report_compares_judges_with_people():
    people = {"ann": {"c1": True, "c2": False, "c3": True}, "bob": {"c1": True, "c2": False, "c3": False}}
    strict = {"c1": True, "c2": False, "c3": True}
    lenient = {"c1": True, "c2": True, "c3": True}
    judges = {"strict": {"runs": [strict, strict]}, "lenient": {"runs": [lenient, strict]}}
    r = report(ITEMS, people, judges)
    assert r["reference"] == {"c1": True, "c2": False}  # c3 is a tie between ann and bob
    assert r["people"]["ann vs bob"]["agreement"] == pytest.approx(2 / 3)
    assert r["judges"]["strict"]["kappa"] == 1 and r["judges"]["strict"]["self_agreement"] == 1
    assert r["judges"]["lenient"]["missed"] == 1 and r["judges"]["lenient"]["self_agreement"] == pytest.approx(2 / 3)
    rows = disagreements(ITEMS, r["reference"], judges)
    assert [(item["id"], verdicts) for item, verdicts in rows] == [
        ("c2", {"strict#1": False, "strict#2": False, "lenient#1": True, "lenient#2": False})]


def test_self_agreement_needs_two_runs():
    assert self_agreement([{"a": True}]) is None


def test_printout(capsys):
    people = {"ann": {"c1": True, "c2": False}}
    print_report(ITEMS, people, {"j": {"runs": [{"c1": True, "c2": True}]}})
    out = capsys.readouterr().out
    assert "Reference: ann" in out and "Disagreeing: j#1" in out
    print_report(ITEMS, people, {})
    assert "No judge results" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        print_report(ITEMS, {}, {})


def test_folders_are_read_by_file_name(tmp_path):
    (tmp_path / "ann.json").write_text('{"c1": true}')
    assert load_folder(tmp_path) == {"ann": {"c1": True}}
    assert load_folder(tmp_path / "missing") == {}
