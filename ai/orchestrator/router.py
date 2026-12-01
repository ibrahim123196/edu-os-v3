"""Milestone 7: one front door. Which workflow a message is for.

The roadmap's rule: no single autonomous agent. Each workflow (answers,
lessons, Work it out, the plan, progress, the calendar) stays what it was;
this only decides which one runs, from a fixed list, and says why.

Two steps:
1. Phrase rules, like the tutor's modes (ai/tutor/modes.py): free,
   instant, testable line by line. Most messages are plain questions and
   end here as "ask" without any cost.
2. Only a message that sounds like a request about the student's own
   studies ("I", "my" with plan, exam, progress...) but matches no rule
   goes to a small AI classifier, which can only answer with one of the
   intents below. Anything it says outside that list is treated as "ask".

What the rules cannot be sure of is better sent to an answer than to the
wrong workflow: an answer to "my exam" is harmless, a plan change is not
-- and a plan change is always shown to the student to confirm first.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from ai.orchestrator.dates import find_date, find_minutes, find_weekdays

log = logging.getLogger(__name__)


class Intent(str, Enum):
    ask = "ask"                    # an answer from the textbook (and the tutor's modes)
    lesson = "lesson"              # the 7-step Full lesson on a topic
    work_it_out = "work_it_out"    # Socratic: solve a problem step by step together
    plan_today = "plan_today"      # what to study today
    calendar = "calendar"          # the plan ahead, as a calendar
    progress = "progress"          # how the student is doing
    plan_change = "plan_change"    # add, move or remove an exam; study minutes


class Change(str, Enum):
    add_exam = "add_exam"
    move_exam = "move_exam"
    remove_exam = "remove_exam"
    set_minutes = "set_minutes"


@dataclass
class Route:
    intent: Intent
    topic: str = ""                  # what it is about, request words removed
    source: str = "default"          # "rule", "ai" or "default"
    cue: str | None = None           # the words that decided it
    change: Change | None = None     # for plan_change
    exam_words: str = ""             # which exam, in the student's words: "physics"
    exam_kind: str = ""              # what kind: "exam", "unit test", "pre-boards"
    when: date | None = None         # an exam's date
    minutes: int | None = None       # study minutes per day
    weekdays: list[int] | None = field(default=None)  # 0 = Monday


def _clean(message: str) -> str:
    return " ".join(message.lower().replace("’", "'").split())


def _after(text: str, match: re.Match) -> str:
    rest = text[match.end():]
    rest = re.sub(r"^\s*(on|about|for|of|in|with|me|please|the topic)\b", "", rest).strip()
    return rest.strip(" ?.!")


# --- plan changes -------------------------------------------------------------

# Longest first, so "unit test" and "pre-boards" are read whole.
_EXAM = (r"(board exams?|unit tests?|class tests?|pre-?boards?|mid-?terms?|finals?|boards?|"
         r"exams?|tests?|papers?)")
_REMOVE = re.compile(rf"\b(remove|delete|cancel|drop|forget|scrap)\b.*\b{_EXAM}\b|"
                     rf"\b{_EXAM}\b.*\b(is |was |got |has been )?(cancelled|canceled|called off)\b")
_MOVE = re.compile(rf"\b{_EXAM}\b.*\b(moved|postponed|rescheduled|shifted|preponed|changed|"
                   rf"pushed|brought forward|now)\b|"
                   rf"\b(move|postpone|reschedule|shift|change)\b.*\b{_EXAM}\b")
_ADD = re.compile(rf"\b(add|new|i have|i've got|i got|there is a|there's a|my|our|upcoming)\b"
                  rf".*\b{_EXAM}\b")
_STUDY_TIME = re.compile(r"\b(i can|i could|i'll|i will|i want to|i'd like to|let me|i have|i only have|"
                         r"set|change|make)\b.*\b(study|studying|revise|time)\b|"
                         r"\bstudy time\b|\b(minutes|mins|hours|hrs) (a|per|each|every) day\b")
# "test me", "practice test": a quiz, not an exam to plan.
_QUIZ_WORDS = re.compile(r"\b(test me|test myself|mock test|quiz|practi[cs]e test|full test)\b")


def _exam_words(text: str) -> tuple[str, str]:
    """Which exam, and what kind: "my physics exam" -> ("physics", "exam")."""
    m = re.search(rf"\b(?:my|the|our|a|an)\s+(?:([a-z0-9 ]{{1,40}}?)\s+)??{_EXAM}\b", text)
    if m:
        words = re.sub(r"\b(new|upcoming|next|first|second|final|exam|test)\b", "", m[1] or "")
        return " ".join(words.split()), m[2]
    m = re.search(rf"\b{_EXAM}\s+(?:in|for|of)\s+([a-z ]{{1,30}}?)(?:\s+(?:is|on|to|has|was)\b|$)",
                  text)
    if m:
        return m[2].strip(), m[1]
    m = re.search(rf"\b{_EXAM}\b", text)
    return "", (m[1] if m else "exam")


# Said by the student about their own plan: "my", "I", or an order.
_OWN = re.compile(r"\b(i|i'm|im|i've|i'll|my|me|our|we|add|new|move|remove|delete|cancel|"
                  r"postpone|reschedule|shift|change|set|got (moved|postponed|rescheduled|"
                  r"cancelled|canceled|preponed|shifted))\b")
# Physics, not an exam: "a test charge is moved to 2/3 of the distance".
_NOT_AN_EXAM = re.compile(r"\btest (charge|particle|mass|body|point|tube|circuit)s?\b")


def _plan_change(text: str, today: date) -> Route | None:
    # "test me", "mock test": a quiz. And a physics question ("a test charge
    # of 2.5 C is placed...") is not about anyone's exam.
    if _QUIZ_WORDS.search(text) or _NOT_AN_EXAM.search(text) or not _OWN.search(text):
        return None
    if _REMOVE.search(text):
        words, kind = _exam_words(text)
        return Route(Intent.plan_change, source="rule", cue="remove exam",
                     change=Change.remove_exam, exam_words=words, exam_kind=kind)
    when = find_date(text, today)
    words, kind = _exam_words(text)
    if _MOVE.search(text) and when:
        return Route(Intent.plan_change, source="rule", cue="move exam", change=Change.move_exam,
                     exam_words=words, exam_kind=kind, when=when)
    if _ADD.search(text) and when:
        return Route(Intent.plan_change, source="rule", cue="add exam", change=Change.add_exam,
                     exam_words=words, exam_kind=kind, when=when)
    minutes = find_minutes(text)
    if _STUDY_TIME.search(text) and minutes is not None:
        return Route(Intent.plan_change, source="rule", cue="study time",
                     change=Change.set_minutes, minutes=minutes, weekdays=find_weekdays(text))
    return None


# --- the rest -----------------------------------------------------------------

_RULES: list[tuple[Intent, re.Pattern]] = [
    (Intent.lesson, re.compile(
        r"\b((give|teach|show) me (a |the )?(full |complete |whole )?lesson|"
        r"(a |the )?(full|complete|whole) lesson|lesson (on|about|for))\b")),
    (Intent.work_it_out, re.compile(
        r"\b(help me (to )?(solve|work out|do|answer|with this (problem|question|numerical))|"
        r"work (it|this|this problem|this question|through it) out|"
        r"(solve|do) (it|this|this problem|this numerical) (with|together with) me|"
        r"guide me through|walk me through (solving|this problem|this question|this numerical)|"
        r"how (do|would|should) i (solve|approach|start) (this|the following)|work it out)\b")),
    (Intent.calendar, re.compile(
        r"\b(calendar|(my |the )?schedule for (the |this |next )?(week|month)|"
        r"(this|next) (week|month)'?s? (plan|schedule)|what('?s| is) (planned|coming up)|"
        r"(plan|schedule) for (the |this |next )?(week|month))\b")),
    (Intent.plan_today, re.compile(
        r"\b(what (should|do|can|shall) i (study|do|revise|practi[cs]e|work on|learn)( today| now| next)?|"
        r"(today'?s|todays|my) (plan|study plan|sessions|tasks)|plan for today|"
        r"what('?s| is) (on |in )?(my plan|today|for today)|what('?s| is) next|"
        r"(show|open|see) (me )?(my )?(study )?plan|study plan)\b")),
    (Intent.progress, re.compile(
        r"\b(how am i doing|how('?m| am) i (doing|going|performing)|"
        r"am i doing (well|ok|okay|good|fine|badly|alright)|my (progress|scores?|marks|results|"
        r"weak (topics|areas|spots|chapters)|strengths|weaknesses)|what am i (weak|bad|good|strong) (at|in)|"
        r"(where|what) (do|should) i (need to )?improve|(show|see) (me )?(my )?progress|"
        r"weak (topics|areas|spots)|how (good|well) (am i|do i know))\b")),
]

# A message about the student's own studies that no rule placed: the AI
# decides. Both a personal word and a studies word, so a physics question
# ("what is a test charge?") never costs a routing call.
_PERSONAL = re.compile(r"\b(i|i'm|im|i've|i'll|my|me|mine)\b")
_STUDIES = re.compile(r"\b(plan|planner|schedule|timetable|exam|exams|test|tests|paper|"
                      r"deadline|calendar|progress|score|scores|marks|result|results|weak|"
                      r"strong|lesson|minutes|hours|revise|revision|syllabus|"
                      r"study|studying)\b")


def by_rules(message: str, today: date) -> Route:
    text = _clean(message)
    change = _plan_change(text, today)
    if change:
        return change
    for intent, pattern in _RULES:
        m = pattern.search(text)
        if m:
            topic = _after(text, m) if intent in (Intent.lesson, Intent.progress) else ""
            return Route(intent, topic=topic, source="rule", cue=m[0])
    return Route(Intent.ask)


def unsure(message: str, route: Route) -> bool:
    """Whether the rules' "ask" is a guess worth a routing call."""
    if route.source != "default":
        return False
    from ai.tutor.modes import Mode, detect

    if detect(message).mode is not Mode.clarify:  # "test me", "revise": the tutor's own
        return False
    text = _clean(message)
    return bool(_PERSONAL.search(text) and _STUDIES.search(text))


# --- the AI classifier ----------------------------------------------------------

SYSTEM = """\
You route a student's message in a study app to exactly one workflow. You do \
not answer it. Reply with one JSON object and nothing else.

Workflows:
- "ask": a question about the subject, or anything else (the default).
- "lesson": they want a full step-by-step lesson on a topic.
- "work_it_out": they want help solving a specific problem step by step.
- "plan_today": what to study today or next.
- "calendar": their study plan for the coming days, weeks or months.
- "progress": how they are doing, scores, weak or strong topics.
- "plan_change": add, move or remove an exam, or change daily study time.

JSON fields: "intent" (one of the above); "topic" (subject words, or ""); \
for plan_change also "change" ("add_exam", "move_exam", "remove_exam" or \
"set_minutes"), "exam" (which exam, in their words, or ""), "date" \
(YYYY-MM-DD or null; today is {today}), "minutes" (per day, or null), \
"weekdays" (list of 0-6, Monday is 0, or null).
If unsure, use "ask"."""


def by_ai(message: str, today: date, llm) -> Route:
    """The classifier. Any failure, or anything off the list, is "ask"."""
    try:
        raw = llm.complete(system=SYSTEM.format(today=today.isoformat()),
                           messages=[{"role": "user", "content": message[:1000]}],
                           max_tokens=150, temperature=0.0)
        start, end = raw.find("{"), raw.rfind("}")
        data = json.loads(raw[start:end + 1])
        intent = Intent(data.get("intent", "ask"))
    except Exception as exc:  # noqa: BLE001 -- a router never fails a message
        log.info("Router fell back to ask: %s", exc)
        return Route(Intent.ask, source="ai", cue="unclear")

    route = Route(intent, topic=str(data.get("topic") or "")[:200], source="ai", cue="ai")
    if intent is Intent.plan_change:
        try:
            route.change = Change(data.get("change"))
            route.exam_words = str(data.get("exam") or "")[:100]
            route.when = date.fromisoformat(data["date"]) if data.get("date") else None
            route.minutes = int(data["minutes"]) if data.get("minutes") is not None else None
            days = data.get("weekdays")
            route.weekdays = sorted({int(d) for d in days if 0 <= int(d) <= 6}) if days else None
        except (ValueError, TypeError, KeyError):
            return Route(Intent.ask, source="ai", cue="unclear change")
    return route


def route(message: str, today: date, llm=None) -> Route:
    """Rules first; the AI only when the rules are unsure and a model is given."""
    found = by_rules(message, today)
    if llm is not None and unsure(message, found):
        return by_ai(message, today, llm)
    return found
