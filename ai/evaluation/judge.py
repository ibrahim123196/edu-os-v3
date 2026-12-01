"""Milestone 8: a stronger model checking EduOS's work, for the paid evals.

A model checking a model still misses things; a person checking every
answer does not scale. The judge is the middle: it reads exactly what the
student saw and exactly the passages the answer stands on, answers fixed
questions in JSON, and its verdicts are saved so a person can read the
failures -- not the thousand passes.

Every paid run says what it will cost and asks first.
"""

from __future__ import annotations

import json


class JudgeError(Exception):
    pass


def ask(llm, system: str, content: str, max_tokens: int = 1200) -> dict:
    """The judge's verdict as a dict; one retry if the JSON is broken."""
    last = ""
    for attempt in range(2):
        prompt = content if attempt == 0 else (
            content + "\n\nYour last reply was not one valid JSON object. Reply with JSON only.")
        raw = llm.complete(system=system, messages=[{"role": "user", "content": prompt}],
                           max_tokens=max_tokens, temperature=0.0)
        start, end = raw.find("{"), raw.rfind("}")
        try:
            return json.loads(raw[start:end + 1])
        except ValueError:
            last = raw
    raise JudgeError(f"no JSON from the judge (cut off, or not JSON): {last[-200:]!r}")


def confirm(what: str, cases: int, per_case: float, yes: bool = False) -> bool:
    """Say the cost, and go ahead only on "y" (or --yes)."""
    print(f"{what}: {cases} cases, about ${cases * per_case:.2f} "
          f"(${per_case:.3f} each; the real cost is printed at the end).")
    if yes:
        return True
    return input("Go ahead? (y/n) ").strip().lower() == "y"
