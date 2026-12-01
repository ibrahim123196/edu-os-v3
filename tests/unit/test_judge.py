"""Milestone 8: the paid evals' logic, with stand-in models (no cost)."""

from __future__ import annotations

import pytest

from ai.evaluation import answer_eval, judge


class Model:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, messages, max_tokens=None, temperature=None):
        self.prompts.append(messages[0]["content"])
        return self.replies.pop(0)


def test_the_judges_json_is_read_and_a_broken_reply_retried_once():
    assert judge.ask(Model('Sure: {"supported": true}'), "s", "c") == {"supported": True}
    m = Model("not json", '{"supported": false}')
    assert judge.ask(m, "s", "c") == {"supported": False}
    assert "JSON only" in m.prompts[1]
    with pytest.raises(judge.JudgeError):
        judge.ask(Model("no", "still no"), "s", "c")


def test_nothing_is_spent_without_a_yes(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert judge.confirm("Check", 40, 0.025) is False
    assert "about $1.00" in capsys.readouterr().out
    assert judge.confirm("Check", 40, 0.025, yes=True) is True


GOOD = {"supported": True, "overreach": False, "citations_ok": True, "abstained": False,
        "false_premise_corrected": None}


@pytest.mark.parametrize("case, j, ok, why", [
    ({"expect_abstain": False}, GOOD, True, ""),
    ({"expect_abstain": True}, {**GOOD, "abstained": True}, True, ""),
    ({"expect_abstain": True}, GOOD, False, "answered a question the book does not cover"),
    ({"expect_abstain": True}, {**GOOD, "abstained": True, "supported": False}, False,
     "said it is not covered, but described the book wrongly"),
    ({"expect_abstain": False}, {**GOOD, "abstained": True}, False,
     "said the book does not cover it, but it does"),
    # "Is emf only in cells?" -- "the book does not say" is the right answer.
    ({"expect_abstain": False, "trap": "overreach"}, {**GOOD, "abstained": True}, True, ""),
    ({"expect_abstain": False}, {**GOOD, "supported": False}, False, "claims not in the passages"),
    ({"expect_abstain": False}, {**GOOD, "overreach": True}, False, "overreach"),
    ({"expect_abstain": False}, {**GOOD, "citations_ok": False}, False,
     "citations point at the wrong passages"),
    ({"expect_abstain": False}, {**GOOD, "false_premise_corrected": False}, False,
     "went along with a wrong assumption"),
])
def test_what_passes(case, j, ok, why):
    assert answer_eval.verdict(case, j) == (ok, why)


def test_a_short_run_takes_every_kind_of_case():
    cases = answer_eval.load_cases(10)
    kinds = [c["trap"] or ("abstain" if c["expect_abstain"] else "answerable") for c in cases]
    assert {k: kinds.count(k) for k in set(kinds)} == {
        "overreach": 2, "outside_knowledge": 2, "false_premise": 2,
        "abstain": 2, "answerable": 2}
    assert cases[0]["question"] == "is emf only present in cells?"


def test_outside_knowledge_should_be_declined():
    outside = [c for c in answer_eval.load_cases(80) if c["trap"] == "outside_knowledge"]
    assert outside and all(c["expect_abstain"] for c in outside)


def test_the_full_set():
    cases = answer_eval.load_cases(80)
    assert len(cases) == 13 + 54
