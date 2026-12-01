"""Milestone 8: comparing two saved retrieval runs."""

from ai.evaluation.retrieval_eval import compare

BEFORE = {"recall@5": 0.82, "mrr": 0.7, "config": {"embedding_model": "a"},
          "at_threshold": {"correctly_abstained": "10/13", "wrongly_abstained": "2/50"}}


def test_a_better_run_says_better_and_a_worse_one_says_worse():
    after = {"recall@5": 0.9, "mrr": 0.65, "config": {"embedding_model": "a"},
             "at_threshold": {"correctly_abstained": "12/13", "wrongly_abstained": "4/50"}}
    lines = "\n".join(compare(BEFORE, after))
    assert "0.82 -> 0.9  (better)" in lines
    assert "0.7 -> 0.65  (WORSE)" in lines
    assert "10/13 -> 12/13  (better)" in lines
    assert "2/50 -> 4/50  (WORSE)" in lines
    assert "settings changed" not in lines


def test_a_settings_change_is_named():
    after = {**BEFORE, "config": {"embedding_model": "b"}}
    assert any("settings changed" in line for line in compare(BEFORE, after))
