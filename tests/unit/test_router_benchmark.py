"""Milestone 8: the router benchmark as a regression test.

The dataset (ai/evaluation/datasets/router.jsonl) holds realistic messages
and where each belongs. A change to the rules must not send any message
wrongly to a plan change, and must not make the free rules worse than they
were when this was written. If a change improves them, raise the floor.
"""

from ai.evaluation.router_eval import evaluate, load

# 102 of 105 on 1 Dec 2026; the other 3 go to the AI check on purpose.
FLOOR = 0.97


def test_no_message_is_wrongly_a_plan_change():
    report = evaluate(load())
    assert report["wrongly_plan_change"] == 0, report


def test_the_rules_are_no_worse_than_before():
    report = evaluate(load())
    assert report["rules_accuracy"] >= FLOOR, report
    assert report["wrong"] == 0, report    # unsure ones go to the AI, not astray
