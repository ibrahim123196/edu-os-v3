"""Milestone 8: a sample of the quiz bank, checked again by a stronger model.

    python -m ai.evaluation.question_eval               # 20 questions, asks first
    python -m ai.evaluation.question_eval --limit 50
    python -m ai.evaluation.question_eval --all         # the whole bank (about $1 for 100)

Every question was checked once when it was made. This is the second look,
on a random sample, so a problem that got through shows up as a rate:
"3 of 20 have a doubtful key" says something about the whole bank. Each
question is judged on:

- key_correct: the option marked right is right;
- one_answer: exactly one option is right;
- self_contained: it can be answered without a figure or example it does
  not show ("the circuit shown", "Example 2.3");
- clear: no ambiguity a careful student would trip over.

Nothing is changed. Problems are printed with the command to retire them
(review_flags), and the run is saved to content/eval_results/.
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime

from ai.evaluation import judge
from ai.evaluation.answer_eval import DEFAULT_JUDGE, _arg
from ai.evaluation.router_eval import RESULTS

DEFAULT_LIMIT = 20
PER_CASE = 0.008  # ~1.5k tokens in, ~200 out with Sonnet 5.5

SYSTEM = """\
You review multiple-choice questions for Class 12 Physics (CBSE, NCERT). \
You are given the question, its options with the one marked correct, and \
its explanation. Judge as a careful teacher:
- "key_correct": the option marked correct really is correct.
- "one_answer": exactly one option is correct.
- "self_contained": answerable from the text alone, with no figure, table \
or worked example it refers to but does not show.
- "clear": no ambiguity that would make a good student choose differently.
- "note": one sentence on the main problem, or "".
Reply with one JSON object with exactly these keys and nothing else."""


def describe(q, concept_name: str) -> str:
    options = "\n".join(f"{'(marked correct) ' if o.is_correct else ''}{chr(65 + i)}. {o.text}"
                        for i, o in enumerate(sorted(q.options, key=lambda o: o.position)))
    return (f"Topic: {concept_name}\nQuestion: {q.stem}\nOptions:\n{options}\n"
            f"Explanation: {q.explanation or '(none)'}")


def main(args: list[str]) -> int:
    from sqlalchemy import select

    from ai.generation import usage
    from ai.generation.llm import get_llm
    from apps.api.config import settings
    from apps.api.curriculum import Concept
    from apps.api.db import session_scope
    from apps.api.quiz import Question, QuestionStatus

    judge_model = _arg(args, "--judge", settings.check_model or DEFAULT_JUDGE)
    with session_scope() as db:
        ids = db.scalars(select(Question.id).where(
            Question.status == QuestionStatus.approved, Question.faulty.is_(False))).all()
        if not ids:
            print("No approved questions to check.")
            return 0
        limit = len(ids) if "--all" in args else int(_arg(args, "--limit", DEFAULT_LIMIT))
        sample = random.Random(_arg(args, "--seed", None)).sample(ids, min(limit, len(ids)))
        if not judge.confirm(f"Check {len(sample)} of {len(ids)} questions with {judge_model}",
                             len(sample), PER_CASE, "--yes" in args):
            print("Nothing spent.")
            return 0

        llm = get_llm(judge_model)
        usage.reset()
        rows = []
        for n, qid in enumerate(sample, 1):
            q = db.get(Question, qid)
            concept = db.get(Concept, q.concept_id)
            try:
                j = judge.ask(llm, SYSTEM, describe(q, concept.name), max_tokens=300)
            except judge.JudgeError as exc:
                j = {"error": str(exc)}
            problems = [k for k in ("key_correct", "one_answer", "self_contained", "clear")
                        if j.get(k) is False] + (["judge failed"] if "error" in j else [])
            rows.append({"id": str(q.id), "concept": concept.name, "stem": q.stem,
                         "judge": j, "problems": problems})
            print(f"  {n:>3}/{len(sample)} {'ok  ' if not problems else 'DOUBT'} "
                  f"{concept.name[:22]:<23}{q.stem[:55]}")

    doubtful = [r for r in rows if r["problems"]]
    report = {
        "when": datetime.now().isoformat(timespec="minutes"), "judge_model": judge_model,
        "bank_size": len(ids), "checked": len(rows), "doubtful": len(doubtful),
        "by_problem": {k: sum(k in r["problems"] for r in rows)
                       for k in ("key_correct", "one_answer", "self_contained", "clear")},
        "cost_usd": {m: round(c, 4) for m, c in usage.snapshot().items()},
        "rows": rows,
    }
    print(f"\n{len(doubtful)} of {len(rows)} look doubtful: " + ", ".join(
        f"{k.replace('_', ' ')} {v}" for k, v in report["by_problem"].items() if v) + ".")
    print("Spent: " + ", ".join(f"{m} ${c:.3f}" for m, c in report["cost_usd"].items()))
    for r in doubtful:
        print(f"\n  - {r['concept']}: {r['stem'][:90]}\n    {', '.join(r['problems'])}: "
              f"{r['judge'].get('note', '')}")
    if doubtful:
        print("\nA person decides: a wrong question is retired with scripts.review_flags "
              "once a student flags it, or by hand.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"questions-{datetime.now():%Y-%m-%d-%H%M}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
