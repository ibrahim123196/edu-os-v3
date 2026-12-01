"""Milestone 8: how often the front door sends a message to the right place.

    python -m ai.evaluation.router_eval                    # the rules only: free
    python -m ai.evaluation.router_eval --save             # and keep this run
    python -m ai.evaluation.router_eval --ai               # and the AI check (costs)

Each case in ai/evaluation/datasets/router.jsonl is a message and where it
should go. Three outcomes for the rules:

- right: the rules sent it where it belongs;
- to the AI: the rules could not place it and would ask the AI. Not an
  error -- that is what the AI check is for -- but each one costs a call;
- wrong: sent somewhere else. The worst kind is a message wrongly sent to
  plan_change; those are listed first, and the regression test allows none.

--ai also runs the AI check on the "to the AI" cases with the configured
model, after showing the estimated cost and asking.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ai.orchestrator import router
from ai.orchestrator.router import Intent

DATASET = Path(__file__).parent / "datasets" / "router.jsonl"
RESULTS = Path(__file__).resolve().parents[2] / "content" / "eval_results"
# Any fixed day: the cases' dates are read relative to it.
TODAY = date(2026, 11, 24)
# One routing call: about 600 tokens in, 60 out, at Haiku 4.5 prices.
COST_PER_AI_CALL = 0.0009


@dataclass
class Case:
    message: str
    intent: str
    change: str | None = None


def load(path: Path = DATASET) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            raw = json.loads(line)
            cases.append(Case(raw["message"], raw["intent"], raw.get("change")))
    return cases


def judge(case: Case, found) -> str:
    """right, to_ai, wrong_change (wrongly a plan change) or wrong."""
    if found.intent.value == case.intent and (
            case.intent != "plan_change" or (found.change and found.change.value == case.change)):
        return "right"
    if found.intent is Intent.plan_change and case.intent != "plan_change":
        return "wrong_change"
    return "wrong"


def evaluate(cases: list[Case], llm=None) -> dict:
    outcomes, rows = Counter(), []
    per_intent: dict[str, Counter] = {}
    for case in cases:
        found = router.by_rules(case.message, TODAY)
        verdict = judge(case, found)
        if verdict != "right" and router.unsure(case.message, found):
            verdict = "to_ai"
            if llm is not None:
                found = router.by_ai(case.message, TODAY, llm)
                verdict = "ai_right" if judge(case, found) == "right" else "ai_wrong"
        outcomes[verdict] += 1
        per_intent.setdefault(case.intent, Counter())[verdict] += 1
        if verdict != "right":
            got = found.intent.value + (f"/{found.change.value}" if found.change else "")
            rows.append((verdict, case.message, case.intent, got))
    total = len(cases)
    return {
        "cases": total,
        "rules_right": outcomes["right"],
        "rules_accuracy": round(outcomes["right"] / total, 3) if total else None,
        "to_ai": outcomes["to_ai"] + outcomes["ai_right"] + outcomes["ai_wrong"],
        "ai_right": outcomes["ai_right"], "ai_wrong": outcomes["ai_wrong"],
        "wrong": outcomes["wrong"],
        "wrongly_plan_change": outcomes["wrong_change"],
        "per_intent": {k: dict(v) for k, v in sorted(per_intent.items())},
        "misses": rows,
    }


def main(args: list[str]) -> int:
    cases = load()
    llm = None
    if "--ai" in args:
        unsure = sum(1 for c in cases if judge(c, router.by_rules(c.message, TODAY)) != "right"
                     and router.unsure(c.message, router.by_rules(c.message, TODAY)))
        print(f"The AI check will run on {unsure} messages: about "
              f"${unsure * COST_PER_AI_CALL:.3f}.")
        if input("Go ahead? (y/n) ").strip().lower() != "y":
            print("Nothing spent.")
            return 0
        from ai.generation.llm import get_llm

        llm = get_llm()

    report = evaluate(cases, llm)
    misses = report.pop("misses")
    print(f"\n{report['cases']} messages. Rules alone right: {report['rules_right']} "
          f"({report['rules_accuracy']:.0%}).")
    print(f"Sent to the AI check: {report['to_ai']}"
          + (f" (it got {report['ai_right']} right, {report['ai_wrong']} wrong)" if llm else "")
          + f". Wrong: {report['wrong']}. Wrongly a plan change: "
          f"{report['wrongly_plan_change']}.")
    print("\nBy where they should go:")
    for intent, counts in report["per_intent"].items():
        print(f"  {intent:<12} " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if misses:
        print("\nNot right by the rules:")
        order = {"wrong_change": 0, "wrong": 1, "ai_wrong": 2, "to_ai": 3, "ai_right": 4}
        for verdict, message, want, got in sorted(misses, key=lambda m: order[m[0]]):
            print(f"  {verdict:<12} want {want:<12} got {got:<24} {message[:60]}")
    if "--save" in args:
        RESULTS.mkdir(parents=True, exist_ok=True)
        out = RESULTS / f"router-{date.today().isoformat()}.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
