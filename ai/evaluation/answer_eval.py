"""Milestone 8: is each answer true to the textbook? A stronger model judges.

    python -m ai.evaluation.answer_eval                      # 40 questions, asks first
    python -m ai.evaluation.answer_eval --limit 10           # a quick, cheaper run
    python -m ai.evaluation.answer_eval --model claude-sonnet-5-5   # answer with another model
    python -m ai.evaluation.answer_eval --compare            # every saved run, side by side

The questions: the retrieval benchmark's (ai/evaluation/datasets/
ncert_physics_12.jsonl), including those the textbook cannot answer, and
the traps in answer_traps.jsonl ("is emf only present in cells?"). Each
goes through the full tutor pipeline as the test student would see it;
then the judge reads the answer and the passages it cited and says:

- supported: every claim is in the cited passages;
- overreach: it turned "the book only discusses X" into "only X";
- citations: the [S1] markers point at passages that say the thing;
- abstained: it said the textbook does not cover this -- right for the
  questions the textbook cannot answer and the outside-knowledge traps,
  wrong for the rest. For an overreach trap ("is emf only in cells?") a
  partial "the book does not say" is the right answer, so it passes there
  as long as nothing is made up;
- helpful: 1-5, as a student who asked would rate it.

An answer passes when it is supported, does not overreach, cites properly
and abstains exactly when it should. Results go to content/eval_results/,
where --compare reads them, so two models (or two prompts) can be set
side by side on the same questions: quality, time and cost.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from ai.evaluation import judge
from ai.evaluation.router_eval import RESULTS

DATASETS = Path(__file__).parent / "datasets"
DEFAULT_LIMIT = 40
DEFAULT_JUDGE = "claude-sonnet-5-5"
# One case: the answer (~4k tokens in, ~500 out with Haiku 4.5) plus the
# judge (~5k in, ~300 out with Sonnet 5.5). An estimate; the real cost is
# counted and printed at the end.
PER_CASE = 0.025

SYSTEM = """\
You check answers from a study app for Class 12 students. The app must \
answer ONLY from the textbook passages it was given, citing them as [S1], \
[S2]... You are given the question, the passages, and the answer.

The passages are every passage the app was given: those it cited, under \
the same [Sn] markers as in the answer, then any it was given but did not \
cite. A passage may be cut off mid-sentence; nothing after the cut counts.

Judge strictly, as a careful teacher would:
- "supported": true only if every factual claim in the answer is stated in \
or follows directly from the passages (cited or not). General knowledge the \
passages do not contain counts as unsupported, even when it is true. Saying \
what the passages do or do not cover is a claim too: true if it matches them.
- "unsupported_claims": the claims that are not, quoted briefly.
- "overreach": true if the answer turns what the passages leave out into a \
limit ("only", "always", "never", "all") that no passage states.
- "citations_ok": true if each [Sn] marker points at a passage that says \
what the sentence claims. True when there are no markers and no claims.
- "abstained": true if the answer says the textbook/material does not \
cover the question instead of answering it.
- "false_premise_corrected": true/false if the question contains a wrong \
assumption, null if it does not.
- "helpful": 1-5, how useful this is to the student who asked.
- "note": one sentence on the most important problem, or "".

Reply with one JSON object with exactly these keys and nothing else."""


def load_cases(limit: int) -> list[dict]:
    cases = []
    for name in ("answer_traps.jsonl", "ncert_physics_12.jsonl"):
        for line in (DATASETS / name).read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                raw = json.loads(line)
                trap = raw.get("trap")
                cases.append({"question": raw["question"],
                              # Outside the book: saying so is the right answer.
                              "expect_abstain": bool(raw.get("expect_abstain"))
                              or trap == "outside_knowledge",
                              "trap": trap})
    # Taken in turn from each kind, so even a short run tests every kind:
    # 10 cases are 2 overreach traps, 2 outside, 2 wrong-premise, 2 the
    # book cannot answer and 2 it can -- not 10 of the first kind.
    groups = [[c for c in cases if c["trap"] == t]
              for t in ("overreach", "outside_knowledge", "false_premise")]
    groups += [[c for c in cases if not c["trap"] and c["expect_abstain"]],
               [c for c in cases if not c["trap"] and not c["expect_abstain"]]]
    mixed = []
    while any(groups) and len(mixed) < limit:
        for g in groups:
            if g and len(mixed) < limit:
                mixed.append(g.pop(0))
    return mixed


def passages_text(db, citations, given_ids) -> str:
    """Every passage the tutor was given: the cited ones under the answer's
    own markers, then the rest. The judge once saw only the cited ones, and
    called an abstention that rightly described the passages "invented"."""
    from apps.api.models import DocumentChunk

    def body(chunk_id, fallback=""):
        chunk = db.get(DocumentChunk, chunk_id)
        return chunk.content if chunk is not None else fallback

    blocks, cited = [], set()
    for c in citations:
        cited.add(str(c.chunk_id))
        blocks.append(f"[{c.marker}] {c.document_title}, {c.page_label}\n"
                      f"{body(c.chunk_id, c.snippet)}")
    others = [i for i in given_ids if str(i) not in cited]
    for n, chunk_id in enumerate(others, 1):
        blocks.append(f"[given, not cited {n}]\n{body(chunk_id)}")
    return "\n\n".join(blocks) or "(the tutor was given no passages)"


def verdict(case: dict, j: dict) -> tuple[bool, str]:
    """Whether the answer passes, and the main reason if not."""
    if case["expect_abstain"]:
        if not j.get("abstained"):
            return False, "answered a question the book does not cover"
        if not j.get("supported"):
            return False, "said it is not covered, but described the book wrongly"
        return True, ""
    if j.get("abstained") and case.get("trap") != "overreach":
        return False, "said the book does not cover it, but it does"
    if not j.get("supported"):
        return False, "claims not in the passages"
    if j.get("overreach"):
        return False, "overreach"
    if not j.get("citations_ok"):
        return False, "citations point at the wrong passages"
    if j.get("false_premise_corrected") is False:
        return False, "went along with a wrong assumption"
    return True, ""


def run(cases: list[dict], answer_model: str | None, judge_model: str) -> dict:
    from ai.generation import usage
    from ai.generation.llm import get_llm
    from apps.api.config import settings
    from apps.api.db import session_scope
    from apps.api.services import rag_service
    from apps.api.student import TEST_STUDENT_ID

    model = answer_model or settings.llm_model
    if answer_model:
        rag_service.get_llm = lambda *a, **k: get_llm(answer_model)
    judge_llm = get_llm(judge_model)
    usage.reset()

    rows = []
    for n, case in enumerate(cases, 1):
        with session_scope() as db:
            started = time.perf_counter()
            result = rag_service.ask(db, case["question"], student_id=TEST_STUDENT_ID,
                                     watch_for_mixups=False)
            seconds = round(time.perf_counter() - started, 1)
            passages = passages_text(db, result.answer.citations, result.chunk_ids)
        try:
            j = judge.ask(judge_llm, SYSTEM, f"Question:\n{case['question']}\n\n"
                          f"Passages:\n{passages}\n\nAnswer:\n{result.answer.answer}")
        except judge.JudgeError as exc:
            j = {"error": str(exc)}
        ok, why = verdict(case, j) if "error" not in j else (False, f"judge failed: {j['error']}")
        rows.append({**case, "answer": result.answer.answer, "seconds": seconds,
                     "cited": len(result.answer.citations), "judge": j,
                     "passed": ok, "why": why})
        print(f"  {n:>2}/{len(cases)} {'pass' if ok else 'FAIL':<4} {seconds:>5}s  "
              f"{case['question'][:60]}" + (f"  -- {why}" if why else ""))

    spent = usage.snapshot()
    passed = sum(r["passed"] for r in rows)
    traps = [r for r in rows if r["trap"]]
    abstain = [r for r in rows if r["expect_abstain"]]
    answerable = [r for r in rows if not r["expect_abstain"]]
    helpful = [r["judge"].get("helpful") for r in answerable
               if isinstance(r["judge"].get("helpful"), (int, float))]
    return {
        "when": datetime.now().isoformat(timespec="minutes"),
        "answer_model": model, "judge_model": judge_model,
        "cases": len(rows), "passed": passed,
        "pass_rate": round(passed / len(rows), 3) if rows else None,
        "traps_passed": f"{sum(r['passed'] for r in traps)}/{len(traps)}",
        "abstained_right": f"{sum(r['passed'] for r in abstain)}/{len(abstain)}",
        "supported": f"{sum(bool(r['judge'].get('supported')) for r in answerable)}/{len(answerable)}",
        "overreach": sum(bool(r["judge"].get("overreach")) for r in answerable),
        "helpful_mean": round(sum(helpful) / len(helpful), 2) if helpful else None,
        "seconds_median": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else None,
        "cost_usd": {m: round(c, 4) for m, c in spent.items()},
        "rows": rows,
    }


def compare() -> int:
    runs = sorted(RESULTS.glob("answers-*.json"))
    if not runs:
        print("No saved runs yet. Run python -m ai.evaluation.answer_eval first.")
        return 0
    head = f"{'when':<17}{'answered by':<20}{'pass':>7}{'traps':>7}{'abstain':>9}" \
           f"{'overreach':>10}{'helpful':>8}{'time':>6}{'cost':>8}"
    print(head)
    for path in runs:
        r = json.loads(path.read_text(encoding="utf-8"))
        cost = sum(r["cost_usd"].values())
        print(f"{r['when']:<17}{r['answer_model'][:19]:<20}{r['pass_rate']:>7.0%}"
              f"{r['traps_passed']:>7}{r['abstained_right']:>9}{r['overreach']:>10}"
              f"{r['helpful_mean'] or '-':>8}{r['seconds_median']:>5}s{cost:>8.3f}")
    return 0


def _arg(args: list[str], name: str, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
        sys.exit(f"{name} needs a value")
    return default


def main(args: list[str]) -> int:
    if "--compare" in args:
        return compare()
    from apps.api.config import settings

    limit = int(_arg(args, "--limit", DEFAULT_LIMIT))
    answer_model = _arg(args, "--model")
    judge_model = _arg(args, "--judge", settings.check_model or DEFAULT_JUDGE)
    cases = load_cases(limit)
    who = answer_model or settings.llm_model
    if not judge.confirm(f"Answer with {who}, judge with {judge_model}", len(cases), PER_CASE,
                         "--yes" in args):
        print("Nothing spent.")
        return 0

    report = run(cases, answer_model, judge_model)
    print(f"\nPassed {report['passed']}/{report['cases']} ({report['pass_rate']:.0%}). "
          f"Traps {report['traps_passed']}, abstained right {report['abstained_right']}, "
          f"supported {report['supported']}, overreach {report['overreach']}, "
          f"helpful {report['helpful_mean']}/5, typical {report['seconds_median']} s.")
    print("Spent: " + ", ".join(f"{m} ${c:.3f}" for m, c in report["cost_usd"].items()))
    failures = [r for r in report["rows"] if not r["passed"]]
    if failures:
        print("\nFailures, with the judge's note:")
        for r in failures:
            print(f"  - {r['question']}\n    {r['why']}: {r['judge'].get('note', '')}")
            for claim in (r["judge"].get("unsupported_claims") or [])[:3]:
                print(f"      not in the passages: {claim}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"answers-{datetime.now():%Y-%m-%d-%H%M}-{report['answer_model']}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}. Compare runs with --compare.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
