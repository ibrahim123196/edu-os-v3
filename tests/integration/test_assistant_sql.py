"""Milestone 7: the front door, on a database. Local only (see conftest).

A student and a subject of their own, as in test_plan_sql. The clock is
fixed, and the AI is a stand-in that must not be called unless expected.
"""

from __future__ import annotations

import json
import uuid
from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, insert, select

from apps.api.ai_limits import AiUsage
from apps.api.curriculum import Chapter, Concept, Subject, Topic, topic_concepts
from apps.api.db import init_db, session_scope
from apps.api.main import app
from apps.api.planner import StudyPlan
from apps.api.quiz import Question, QuestionKind, QuestionOption, QuestionStatus
from apps.api.routes import assistant as assistant_route
from apps.api.routes import plan as plan_route
from apps.api.services import plan_service
from apps.api.student import Student

pytestmark = pytest.mark.integration

TAG = "a" + uuid.uuid4().hex[:5]
MON = date(2026, 11, 16)


class NoModel:
    def complete(self, *a, **k):
        raise AssertionError("the AI was asked, but the rules should have decided")


@pytest.fixture
def world(monkeypatch):
    init_db()
    with session_scope() as db:
        student = Student(id=uuid.uuid4(), display_name=f"door {TAG}")
        subject = Subject(code=f"door-{TAG}", name=f"Doorway {TAG}")
        db.add_all([student, subject])
        db.flush()
        chapter = Chapter(subject_id=subject.id, number=1, name="Charges")
        db.add(chapter)
        db.flush()
        concepts = []
        for i, name in enumerate(["Charge", "Coulomb"]):
            topic = Topic(chapter_id=chapter.id, number=f"1.{i + 1}", name=name)
            concept = Concept(slug=f"door-{TAG}-{i}", name=f"{name} {TAG}")
            db.add_all([topic, concept])
            db.flush()
            db.execute(insert(topic_concepts).values(topic_id=topic.id, concept_id=concept.id))
            for k in range(3):
                q = Question(concept_id=concept.id, kind=QuestionKind.multiple_choice,
                             stem=f"About {name} {TAG} {k}?", explanation="x",
                             status=QuestionStatus.approved)
                q.options = [QuestionOption(position=0, text="A", is_correct=True),
                             QuestionOption(position=1, text="B", is_correct=False)]
                db.add(q)
            concepts.append(concept.id)
        ids = {"student": student.id, "subject": subject.id, "chapter": chapter.id,
               "concepts": concepts}

    model = {"llm": NoModel()}
    monkeypatch.setattr(assistant_route, "active_student_id", lambda: ids["student"])
    monkeypatch.setattr(plan_route, "active_student_id", lambda: ids["student"])
    monkeypatch.setattr(plan_service, "today", lambda: MON)
    monkeypatch.setattr("ai.generation.llm.get_llm", lambda *a, **k: model["llm"])
    with TestClient(app) as client:
        def say(message):
            r = client.post("/assistant", json={"message": message})
            assert r.status_code == 200, r.text
            return r.json()
        yield client, say, ids, model

    with session_scope() as db:
        db.execute(delete(Question).where(Question.concept_id.in_(ids["concepts"])))
        db.execute(delete(Student).where(Student.id == ids["student"]))
        db.execute(delete(Concept).where(Concept.id.in_(ids["concepts"])))
        db.execute(delete(Subject).where(Subject.id == ids["subject"]))


def _plan(ids):
    with session_scope() as db:
        return db.scalar(select(StudyPlan).where(StudyPlan.student_id == ids["student"]))


def _confirm(client, out):
    r = client.put("/plan/settings", json=out["action"]["settings"])
    assert r.status_code == 200, r.text
    return r.json()


def _setup(client, say):
    out = say(f"my doorway {TAG} exam is on 15 dec")
    return _confirm(client, out)


# --- questions and the existing workflows ------------------------------------------


def test_a_question_goes_to_the_answer_flow_for_free(world):
    client, say, ids, model = world
    out = say("why is the electric field zero inside a conductor?")
    assert out["action"] == {"kind": "ask"} and out["source"] == "default"


def test_lessons_and_working_out_go_to_their_sections(world):
    client, say, ids, model = world
    out = say("give me a full lesson on capacitance")
    assert out["action"] == {"kind": "lesson", "topic": "capacitance"}
    out = say("help me solve this: two charges of 2 uC are 3 m apart")
    assert out["action"]["kind"] == "work_it_out"
    assert out["action"]["question"].startswith("help me solve")


# --- adding an exam, with a confirm step --------------------------------------------


def test_an_exam_is_proposed_and_saved_only_when_confirmed(world):
    client, say, ids, model = world
    out = say(f"my doorway {TAG} exam is on 15 dec")
    action = out["action"]
    assert action["kind"] == "confirm"
    assert action["summary"] == (f'Add "Doorway {TAG} exam" on Tue 15 Dec 2026, covering '
                                 f"all 1 Doorway {TAG.title()} chapters?")
    assert action["settings"]["exams"] == [{"name": f"Doorway {TAG} exam", "date": "2026-12-15",
                                            "chapter_ids": [str(ids["chapter"])]}]
    assert _plan(ids) is None                     # nothing saved yet
    _confirm(client, out)
    assert _plan(ids) is not None


def test_no_plan_yet_says_how_to_start(world):
    client, say, ids, model = world
    out = say("what should I study today?")
    assert out["action"]["kind"] == "say" and "don't have a study plan" in out["action"]["text"]


def test_today_and_the_calendar_as_cards(world):
    client, say, ids, model = world
    _setup(client, say)
    out = say("what should I study today?")
    card = out["action"]
    assert card["kind"] == "card" and card["tab"] == "plan"
    assert card["title"].startswith("Today: ") and card["lines"]
    assert f"Doorway {TAG} exam in 29 days" in card["note"]
    cal = say("what's planned for next week")["action"]
    assert cal["section"] == "calendar" and cal["title"] == "The next 7 days"


def test_moving_an_exam(world):
    client, say, ids, model = world
    _setup(client, say)
    out = say(f"my doorway {TAG} exam has been postponed to 20 december")
    assert out["action"]["summary"] == (f'Move "Doorway {TAG} exam" from Tue 15 Dec 2026 '
                                        "to Sun 20 Dec 2026?")
    assert out["action"]["settings"]["exams"][0]["date"] == "2026-12-20"
    with session_scope() as db:      # unchanged until confirmed
        assert db.scalar(select(StudyPlan).where(StudyPlan.student_id == ids["student"])
                         ).exams[0].exam_date == date(2026, 12, 15)
    _confirm(client, out)
    with session_scope() as db:
        assert db.scalar(select(StudyPlan).where(StudyPlan.student_id == ids["student"])
                         ).exams[0].exam_date == date(2026, 12, 20)


def test_adding_an_exam_that_is_already_there_moves_it(world):
    client, say, ids, model = world
    _setup(client, say)
    out = say(f"my doorway {TAG} exam is on 18 dec")
    assert out["action"]["summary"].startswith(f'Move "Doorway {TAG} exam"')


def test_the_only_exam_cannot_be_removed(world):
    client, say, ids, model = world
    _setup(client, say)
    out = say(f"remove my doorway {TAG} exam")
    assert out["action"]["kind"] == "say" and "only exam" in out["action"]["text"]


def test_removing_one_of_two(world):
    client, say, ids, model = world
    _setup(client, say)
    _confirm(client, say("i have a unit test on 1 dec, chapter 1"))
    out = say("cancel my unit test")
    assert out["action"]["summary"] == 'Remove "Unit test" (Tue 1 Dec 2026) from your plan?'
    assert [e["name"] for e in out["action"]["settings"]["exams"]] == [f"Doorway {TAG} exam"]


def test_which_exam_is_asked_when_unclear(world):
    client, say, ids, model = world
    _setup(client, say)
    _confirm(client, say("i have a unit test on 1 dec, chapter 1"))
    out = say("my chemistry exam has been moved to 5 jan")
    assert out["action"]["kind"] == "say" and "You have:" in out["action"]["text"]


def test_study_minutes(world):
    client, say, ids, model = world
    _setup(client, say)
    out = say("i can study 90 minutes on weekdays")
    assert out["action"]["summary"] == "Study 90 minutes on weekdays?"
    assert out["action"]["settings"]["minutes"] == [90, 90, 90, 90, 90, 120, 60]


def test_a_change_that_could_not_be_saved_is_not_offered(world):
    client, say, ids, model = world
    out = say(f"my doorway {TAG} exam is on 2026-11-01")     # before today
    assert out["action"]["kind"] == "say"
    assert "can't go in your plan" in out["action"]["text"]
    assert _plan(ids) is None


def test_progress_with_nothing_answered(world):
    client, say, ids, model = world
    out = say("how am i doing")
    assert out["action"]["kind"] == "say" and "haven't answered" in out["action"]["text"]


# --- the AI, only when unsure -------------------------------------------------------


class Model:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, messages, max_tokens=None, temperature=None):
        self.calls += 1
        return self.reply


def test_an_unclear_request_asks_the_ai_and_counts_it(world):
    client, say, ids, model = world
    model["llm"] = Model(json.dumps({"intent": "plan_today", "topic": ""}))
    out = say("am i ready for my exam?")
    assert model["llm"].calls == 1 and out["source"] == "ai"
    assert out["intent"] == "plan_today"
    with session_scope() as db:
        kinds = db.scalars(select(AiUsage.kind).where(AiUsage.student_id == ids["student"])).all()
    assert kinds == ["route"]


def test_the_kind_of_exam_tells_two_apart(world):
    client, say, ids, model = world
    first = say(f"my doorway {TAG} mid-term is on 15 dec")
    _confirm(client, first)
    _confirm(client, say(f"my doorway {TAG} boards are on 20 jan"))
    out = say(f"my doorway {TAG} mid-term has been moved to 18 dec")
    assert out["action"]["summary"].startswith(f'Move "Doorway {TAG} mid-term"'), out
