"""The front door's router, on the wordings students type."""

from __future__ import annotations

import json
from datetime import date

import pytest

from ai.orchestrator import dates
from ai.orchestrator.router import Change, Intent, by_ai, by_rules, route, unsure

TODAY = date(2026, 11, 24)   # a Tuesday


def r(message):
    return by_rules(message, TODAY)


# --- plain questions stay questions, for free ------------------------------------

@pytest.mark.parametrize("message", [
    "what is capacitance",
    "why is the electric field zero inside a conductor?",
    "explain gauss's law",
    "quiz me on capacitors",                      # the tutor's own modes handle these
    "test me on chapter 2",
    "revise coulomb's law",
    "teach me electric potential",                # an answer, not a lesson (handoff rule)
    "a test charge of 2.5 C is placed 15-12 cm away. what is the force?",
    "what is a test charge?",
    "how long does a 60 W bulb take to use 1 kWh, in hours?",
    "what happens to the sun's field on monday",
])
def test_plain_questions_are_answered(message):
    found = r(message)
    assert found.intent is Intent.ask, found
    assert not unsure(message, found)            # and cost nothing to route


# --- each workflow ----------------------------------------------------------------

@pytest.mark.parametrize("message, intent", [
    ("give me a full lesson on capacitance", Intent.lesson),
    ("lesson on gauss's law", Intent.lesson),
    ("teach me a lesson about electric dipoles", Intent.lesson),
    ("help me solve this: two charges of 2 uC are 3 m apart, find the force", Intent.work_it_out),
    ("can you walk me through this problem? a capacitor of 4 uF...", Intent.work_it_out),
    ("how do i solve this numerical", Intent.work_it_out),
    ("what should i study today", Intent.plan_today),
    ("What do I do next?", Intent.plan_today),
    ("show my plan", Intent.plan_today),
    ("today's plan", Intent.plan_today),
    ("what's planned for next week", Intent.calendar),
    ("show me the calendar", Intent.calendar),
    ("my schedule for the month", Intent.calendar),
    ("how am i doing", Intent.progress),
    ("how am I doing in electrostatics?", Intent.progress),
    ("what am i weak at", Intent.progress),
    ("show my progress", Intent.progress),
    ("my weak topics", Intent.progress),
])
def test_workflows_by_rule(message, intent):
    found = r(message)
    assert found.intent is intent and found.source == "rule", found


def test_the_topic_is_kept_for_lessons_and_progress():
    assert r("give me a full lesson on capacitance").topic == "capacitance"
    assert r("how am i doing in electrostatics?").topic == "electrostatics"


# --- plan changes -------------------------------------------------------------------

@pytest.mark.parametrize("message, exam, when", [
    ("my physics exam is on 15 dec", "physics", date(2026, 12, 15)),
    ("I have a chemistry test on 3rd December", "chemistry", date(2026, 12, 3)),
    ("add exam physics boards on 2027-03-01", "", date(2027, 3, 1)),
    ("my maths paper is on 10/01", "maths", date(2027, 1, 10)),
    ("i've got a unit test on friday", "", date(2026, 11, 27)),
    ("my pre-boards are in 3 weeks", "", date(2026, 12, 15)),
])
def test_adding_an_exam(message, exam, when):
    found = r(message)
    assert (found.intent, found.change) == (Intent.plan_change, Change.add_exam), found
    assert found.when == when
    assert found.exam_words == exam


def test_the_kind_of_exam_is_kept_for_its_name():
    assert r("i've got a unit test on friday").exam_kind == "unit test"
    assert r("my pre-boards are in 3 weeks").exam_kind == "pre-boards"
    assert r("my physics exam is on 15 dec").exam_kind == "exam"


def test_moving_an_exam():
    found = r("my physics exam has been postponed to 20 december")
    assert found.change is Change.move_exam and found.when == date(2026, 12, 20)
    assert found.exam_words == "physics"
    assert r("reschedule the chemistry exam to jan 5").change is Change.move_exam


def test_removing_an_exam():
    found = r("remove my chemistry exam")
    assert found.change is Change.remove_exam and found.exam_words == "chemistry"
    assert r("my maths test got cancelled").change is Change.remove_exam


@pytest.mark.parametrize("message, minutes, days", [
    ("i can study 90 minutes on weekdays", 90, [0, 1, 2, 3, 4]),
    ("I can only study 2 hours on saturday", 120, [5]),
    ("set my study time to 1.5 hours a day", 90, list(range(7))),
    ("i want to study an hour and a half on weekends", 90, [5, 6]),
    ("i can study 45 mins", 45, None),
])
def test_study_time(message, minutes, days):
    found = r(message)
    assert (found.intent, found.change) == (Intent.plan_change, Change.set_minutes), found
    assert (found.minutes, found.weekdays) == (minutes, days)


def test_an_exam_without_a_date_is_not_guessed():
    found = r("my physics exam is coming up")
    assert found.intent is not Intent.plan_change
    assert unsure("my physics exam is coming up", found)     # the AI may place it


# --- when the AI is asked ------------------------------------------------------------

class Model:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, messages, max_tokens=None, temperature=None):
        self.calls += 1
        assert "plan_change" in system and "2026-11-24" in system
        return self.reply


def test_the_ai_is_only_asked_about_unclear_personal_requests():
    model = Model(json.dumps({"intent": "progress", "topic": ""}))
    assert route("what is capacitance", TODAY, model).intent is Intent.ask
    assert route("what should i study today", TODAY, model).intent is Intent.plan_today
    assert model.calls == 0
    found = route("am i ready for my exam?", TODAY, model)
    assert model.calls == 1 and found.intent is Intent.progress and found.source == "ai"


def test_the_ai_can_read_a_plan_change():
    model = Model('{"intent": "plan_change", "change": "add_exam", "exam": "physics", '
                  '"date": "2026-12-15", "minutes": null, "weekdays": null}')
    found = by_ai("physics exam fixed for the fifteenth of next month", TODAY, model)
    assert (found.change, found.exam_words, found.when) == (
        Change.add_exam, "physics", date(2026, 12, 15))


@pytest.mark.parametrize("reply", [
    "I think they want help", '{"intent": "delete_everything"}',
    '{"intent": "plan_change", "change": "add_exam", "date": "soon"}', ""])
def test_anything_odd_from_the_ai_is_just_answered(reply):
    assert by_ai("my exam thing", TODAY, Model(reply)).intent is Intent.ask


def test_no_model_means_rules_only():
    assert route("am i ready for my exam?", TODAY, None).intent is Intent.ask


# --- reading dates and minutes ----------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("15 dec", date(2026, 12, 15)), ("15th of December 2027", date(2027, 12, 15)),
    ("dec 15", date(2026, 12, 15)), ("December 15th, 2026", date(2026, 12, 15)),
    ("15/12", date(2026, 12, 15)), ("15-12-2026", date(2026, 12, 15)),
    ("15.12.2026", date(2026, 12, 15)), ("2026-12-15", date(2026, 12, 15)),
    ("1 jan", date(2027, 1, 1)),           # already past this year: next year
    ("tomorrow", date(2026, 11, 25)), ("in 2 weeks", date(2026, 12, 8)),
    ("on friday", date(2026, 11, 27)), ("next tuesday", date(2026, 12, 1)),
    ("31 feb", None), ("2.5", None), ("nothing here", None),
])
def test_dates(text, expected):
    assert dates.find_date(text, TODAY) == expected
