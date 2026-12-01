"""Milestone 7: the front door. A message in; which workflow, and what to show.

The router (ai/orchestrator/router.py) names the workflow. This turns that
into something the page can act on:

- "ask", "lesson", "work_it_out": the page runs the existing flow, which
  stays exactly as it was (and does its own AI work, counted as before);
- "plan_today", "calendar", "progress": a short card made from the plan
  and the progress report, with a button to the full tab -- no AI;
- "plan_change": a proposal (the whole new plan settings) and one sentence
  saying what would change. Nothing is saved here. The page saves it with
  the Plan tab's own PUT /plan/settings only when the student confirms, so
  the same checks apply. A proposal is tried on the database first and
  rolled back, so one that could not be saved is never offered.

Only a message the rules could not place uses the AI, and that call counts
against the student's limits like any other (apps/api/ai_limits.py).
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import date

from sqlalchemy.orm import Session

from ai.orchestrator import router
from ai.orchestrator.router import Change, Intent, Route
from apps.api.services import plan_service
from apps.api.services.plan_service import PlanError

log = logging.getLogger(__name__)

# A new plan's week when an exam is added before there is a plan: the
# Plan tab's own starting values.
DEFAULT_MINUTES = [60, 60, 60, 60, 60, 120, 60]
WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _nice(d: date) -> str:
    return d.strftime("%a %d %b %Y").replace(" 0", " ")


def _days(weekdays: list[int]) -> str:
    if weekdays == list(range(7)):
        return "every day"
    if weekdays == [0, 1, 2, 3, 4]:
        return "on weekdays"
    if weekdays == [5, 6]:
        return "at weekends"
    names = [WEEKDAY_NAMES[d] + "s" for d in weekdays]
    return "on " + (", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0])


def _say(intent: Intent, found: Route, text: str, tab: str | None = None) -> dict:
    return _out(intent, found, {"kind": "say", "text": text, "tab": tab})


def _out(intent: Intent, found: Route, action: dict, understood: str = "") -> dict:
    return {"intent": intent.value, "source": found.source, "cue": found.cue,
            "understood": understood, "action": action}


# --- cards ----------------------------------------------------------------------

def _plan_card(db: Session, student_id: uuid.UUID, found: Route) -> dict:
    view = plan_service.view(db, student_id)
    if view.get("settings") is None:
        return _say(found.intent, found, "You don't have a study plan yet. Tell me your exam, "
                    "like \"my physics exam is on 15 Dec\", or set one up on the Plan tab.", "plan")
    db.commit()  # today's sessions are kept once given out
    exams = [e for e in view["settings"]["exams"] if not e["past"]]
    note = ", ".join(f"{e['name']} in {e['days_left']} day{'s' if e['days_left'] != 1 else ''}"
                     for e in exams[:3])
    if found.intent is Intent.calendar:
        lines = []
        for d in view.get("calendar", [])[:7]:
            if d["sessions"]:
                mins = sum(s["minutes"] for s in d["sessions"])
                lines.append(f"{_nice(date.fromisoformat(d['date']))[:-5]}: "
                             f"{len(d['sessions'])} session{'s' if len(d['sessions']) != 1 else ''}, "
                             f"{mins} min")
        return _out(found.intent, found, {
            "kind": "card", "title": "The next 7 days", "lines": lines or ["Nothing planned."],
            "note": note, "tab": "plan", "section": "calendar", "button": "Open the calendar"},
            "your study calendar")
    todo = view.get("today_sessions", [])
    lines = [f"{'' if s['kind'] == 'test' else 'Quiz: '}{s['label']} · {s['minutes']} min"
             + (" · done" if s.get("status") == "done" else "") for s in todo]
    left = [s for s in todo if s.get("status") != "done"]
    title = ("Today: all done" if todo and not left else
             f"Today: {len(left)} session{'s' if len(left) != 1 else ''} to do" if todo
             else "Nothing planned today")
    return _out(found.intent, found, {"kind": "card", "title": title, "lines": lines,
                                      "note": note, "tab": "plan", "button": "Open my plan"},
                "what to study today")


def _matches(words: str, *names: str) -> bool:
    wanted = set(re.findall(r"[a-z]{3,}", words.lower()))
    have = set(re.findall(r"[a-z]{3,}", " ".join(n or "" for n in names).lower()))
    # "electrostatics" finds "Electrostatic potential": compare stems.
    return bool(wanted) and all(any(h.startswith(w[:6]) or w.startswith(h[:6]) for h in have)
                                for w in wanted)


def _pct(r: dict) -> str:
    return f"{round(r['mastery'] * 100)}%"


def _progress_card(db: Session, student_id: uuid.UUID, found: Route) -> dict:
    from apps.api.services.mastery_service import progress_report

    report = progress_report(db, student_id)
    if not report["questions_answered"]:
        return _say(found.intent, found, "You haven't answered any quiz questions yet, so there's "
                    "nothing to judge. Try a quiz on the Practise tab, or ask \"quiz me on "
                    "capacitance\".", "quiz")
    topic = found.topic.strip()
    if topic:
        chosen = [r for r in report["concepts"] if _matches(topic, r["concept"], r["chapter"])]
        if not chosen:
            return _say(found.intent, found, f"I couldn't find \"{topic}\" among your topics. "
                        "The Progress tab lists them all.", "progress")
        tried = [r for r in chosen if r["attempts"]]
        lines = [f"{r['concept']}: {_pct(r)} from {r['attempts']} answer"
                 f"{'s' if r['attempts'] != 1 else ''}" + (" · weak" if r["weak"] else "")
                 for r in sorted(tried, key=lambda r: r["mastery"])[:8]]
        untried = len(chosen) - len(tried)
        if untried:
            lines.append(f"{untried} topic{'s' if untried != 1 else ''} not tried yet")
        return _out(found.intent, found, {
            "kind": "card", "title": f"Your progress: {topic}", "lines": lines,
            "note": "", "tab": "progress", "button": "Open progress"}, f"your progress on {topic}")
    lines = [f"{r['concept']}: {_pct(r)} from {r['attempts']} answers" + (
        f" (likely because of {r['likely_cause']})" if r.get("likely_cause") else "")
        for r in report["weakest"][:4]]
    title = (f"{report['questions_answered']} answers on {report['concepts_attempted']} of "
             f"{report['concepts_total']} topics")
    return _out(found.intent, found, {
        "kind": "card", "title": title,
        "lines": (["Weakest:"] + lines) if lines else ["No weak topics so far."],
        "note": "", "tab": "progress", "button": "Open progress"}, "your progress")


# --- plan changes ------------------------------------------------------------------

def _chapters_for(message: str, words: str, chapters: list[dict]) -> tuple[list[str], str]:
    """Which chapters a new exam covers, and how that was decided."""
    text = message.lower()
    m = re.search(r"\bchap(?:ter)?s?\s+((?:\d+\s*(?:,|and|&|to|-)?\s*)+)", text)
    if m:
        nums: set[str] = set()
        for a, b in re.findall(r"(\d+)\s*(?:to|-)\s*(\d+)", m[1]):
            nums |= {str(n) for n in range(int(a), int(b) + 1)}
        nums |= set(re.findall(r"\d+", m[1]))
        picked = [c["id"] for c in chapters if str(c["number"]) in nums]
        if picked:
            return picked, f"chapter{'s' if len(picked) != 1 else ''} {', '.join(sorted(nums))}"
    subjects = {(c.get("subject") or "").lower() for c in chapters}
    for s in subjects:
        if s and (s in text or (words and _matches(words, s))):
            picked = [c["id"] for c in chapters if (c.get("subject") or "").lower() == s]
            return picked, f"all {len(picked)} {s.title()} chapters"
    return [c["id"] for c in chapters], f"all {len(chapters)} chapters"


def _find_exam(found: Route, exams: list[dict]) -> tuple[dict | None, str]:
    """The exam the student means, or None and what to say."""
    upcoming = [e for e in exams if not e["past"]]
    if not upcoming:
        return None, "There are no upcoming exams in your plan."
    words = " ".join(w for w in (found.exam_words, found.exam_kind) if w)
    specific = found.exam_kind not in ("", "exam", "exams", "test", "tests")
    hits = [e for e in upcoming if found.exam_words and _matches(found.exam_words, e["name"])]
    if specific and len(hits) != 1:
        # "my physics mid-term": the kind tells "Physics mid-term" from "Physics boards".
        by_kind = [e for e in (hits or upcoming) if _matches(found.exam_kind, e["name"])]
        hits = by_kind or hits
    if len(hits) == 1:
        return hits[0], ""
    if not hits and len(upcoming) == 1 and not found.exam_words:
        return upcoming[0], ""
    listing = "; ".join(f"{e['name']} ({_nice(date.fromisoformat(e['date']))})" for e in upcoming)
    if hits:
        return None, f'More than one exam matches "{words}". Which one? You have: {listing}.'
    by = f' by "{words}"' if words else ""
    return None, f"I couldn't tell which exam you mean{by}. You have: {listing}."


def _exam_name(found: Route) -> str:
    kind = found.exam_kind or "exam"
    words = found.exam_words.strip()
    name = f"{words} {kind}" if words else kind
    return name[:1].upper() + name[1:]


def _propose(db: Session, student_id: uuid.UUID, found: Route, message: str) -> dict:
    view = plan_service.view(db, student_id)
    db.rollback()  # looking only: nothing from building the view is kept here
    chapters = view.get("chapters") or []
    settings = view.get("settings")
    exams = [] if settings is None else [e for e in settings["exams"] if not e["past"]]
    minutes = list(DEFAULT_MINUTES if settings is None else settings["minutes"])
    proposed = [{"name": e["name"], "date": e["date"], "chapter_ids": e["chapter_ids"]}
                for e in exams]
    today = plan_service.today()

    if found.change is Change.set_minutes:
        if found.minutes is None:
            return _say(found.intent, found, "How many minutes a day? For example \"I can "
                        "study 90 minutes on weekdays\".")
        if settings is None:
            return _say(found.intent, found, "Add an exam first, then your study time: for "
                        "example \"my physics exam is on 15 Dec\".", "plan")
        days = found.weekdays or list(range(7))
        for d in days:
            minutes[d] = found.minutes
        summary = f"Study {found.minutes} minutes {_days(days)}?"

    elif found.change is Change.add_exam:
        if found.when is None:
            return _say(found.intent, found, "When is the exam? For example \"my physics exam "
                        "is on 15 Dec\".")
        name = _exam_name(found)
        same = next((e for e in exams if e["name"].lower() == name.lower()), None)
        if same is not None:
            same_date = date.fromisoformat(same["date"])
            if same_date == found.when:
                return _say(found.intent, found, f"{same['name']} is already in your plan on "
                            f"{_nice(same_date)}.", "plan")
            found.change = Change.move_exam
            return _move(db, student_id, found, same, proposed, minutes, view)
        if not chapters:
            return _say(found.intent, found, "There are no chapters to plan yet.")
        chosen, how = _chapters_for(message, found.exam_words, chapters)
        proposed.append({"name": name, "date": found.when.isoformat(), "chapter_ids": chosen})
        summary = f"Add \"{name}\" on {_nice(found.when)}, covering {how}?"

    elif found.change in (Change.move_exam, Change.remove_exam):
        if settings is None:
            return _say(found.intent, found, "You don't have a study plan yet, so there's no "
                        "exam to change.", "plan")
        exam, problem = _find_exam(found, settings["exams"])
        if exam is None:
            return _say(found.intent, found, problem, "plan")
        if found.change is Change.move_exam:
            return _move(db, student_id, found, exam, proposed, minutes, view)
        if len(exams) == 1:
            return _say(found.intent, found, f"{exam['name']} is the only exam in your plan, and "
                        "a plan needs at least one. Add the next exam first, then remove this one.",
                        "plan")
        proposed = [e for e in proposed if e["name"] != exam["name"]]
        summary = f"Remove \"{exam['name']}\" ({_nice(date.fromisoformat(exam['date']))}) " \
                  "from your plan?"
    else:
        return _out(Intent.ask, found, {"kind": "ask"})

    return _checked(db, student_id, found, proposed, minutes, summary, today)


def _move(db, student_id, found, exam, proposed, minutes, view) -> dict:
    if found.when is None:
        return _say(found.intent, found, f"When is {exam['name']} now?")
    old = date.fromisoformat(exam["date"])
    if old == found.when:
        return _say(found.intent, found, f"{exam['name']} is already on {_nice(old)}.", "plan")
    for e in proposed:
        if e["name"] == exam["name"]:
            e["date"] = found.when.isoformat()
    summary = f"Move \"{exam['name']}\" from {_nice(old)} to {_nice(found.when)}?"
    return _checked(db, student_id, found, proposed, minutes, summary, plan_service.today())


def _checked(db, student_id, found, proposed, minutes, summary, today) -> dict:
    """Offer the change only if it could be saved: tried, then undone."""
    try:
        with db.begin_nested():
            plan_service.save_settings(
                db, student_id,
                [{**e, "date": date.fromisoformat(e["date"])} for e in proposed], minutes)
            raise _TryOnly
    except _TryOnly:
        pass
    except PlanError as exc:
        db.rollback()
        return _say(found.intent, found, f"That can't go in your plan: {exc.message}", "plan")
    db.rollback()
    return _out(found.intent, found, {
        "kind": "confirm", "summary": summary,
        "settings": {"exams": proposed, "minutes": minutes}}, "a change to your plan")


class _TryOnly(Exception):
    """Raised to undo a trial save."""


# --- the front door ----------------------------------------------------------------

def handle(db: Session, student_id: uuid.UUID, message: str, get_llm=None, charge=None) -> dict:
    """What to do with a message. charge() is called before the AI is used."""
    today = plan_service.today()
    found = router.by_rules(message, today)
    if get_llm is not None and router.unsure(message, found):
        if charge is not None:
            charge()
        found = router.by_ai(message, today, get_llm())
    log.info("Routed %r -> %s (%s: %s)", message[:80], found.intent.value, found.source, found.cue)

    if found.intent is Intent.lesson:
        topic = found.topic or message
        return _out(found.intent, found, {"kind": "lesson", "topic": topic}, f"a full lesson on {topic}")
    if found.intent is Intent.work_it_out:
        return _out(found.intent, found, {"kind": "work_it_out", "question": message},
                    "working this out step by step")
    if found.intent in (Intent.plan_today, Intent.calendar):
        return _plan_card(db, student_id, found)
    if found.intent is Intent.progress:
        return _progress_card(db, student_id, found)
    if found.intent is Intent.plan_change:
        return _propose(db, student_id, found, message)
    return _out(Intent.ask, found, {"kind": "ask"})
