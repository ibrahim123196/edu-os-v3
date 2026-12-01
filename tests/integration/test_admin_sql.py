"""Milestone 8: the admin page and the records behind it. Local database only."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from apps.api import auth
from apps.api.ai_limits import AiUsage
from apps.api.config import get_settings
from apps.api.db import init_db, session_scope
from apps.api.main import app
from apps.api.models import Conversation, Message
from apps.api.observability import LimitRefusal, RouteLog
from apps.api.student import Student

pytestmark = pytest.mark.integration
PASSWORD = "correct horse battery"


@pytest.fixture
def world(monkeypatch):
    init_db()
    monkeypatch.setattr(get_settings(), "require_login", True)
    auth.clear_cache()
    auth.reset_failures()
    tag = uuid.uuid4().hex[:6]
    ids = {"tag": tag}
    with session_scope() as db:
        for who, admin in (("boss", True), ("kid", False)):
            s = Student(id=uuid.uuid4(), display_name=f"{who} {tag}",
                        email=f"{who}-{tag}@example.com", is_admin=admin,
                        password_hash=auth.hash_password(PASSWORD))
            db.add(s)
            db.flush()
            ids[who] = s.id
    yield ids
    with session_scope() as db:
        db.execute(delete(Student).where(Student.id.in_([ids["boss"], ids["kid"]])))
    auth.clear_cache()


def _client(ids, who):
    c = TestClient(app)
    assert c.post("/auth/login", json={"email": f"{who}-{ids['tag']}@example.com",
                                       "password": PASSWORD}).status_code == 200
    return c


def test_only_admins_can_open_it(world):
    assert TestClient(app).get("/admin/overview").status_code == 401
    assert _client(world, "kid").get("/admin/overview").status_code == 403
    assert _client(world, "kid").get("/auth/me").json()["is_admin"] is False
    boss = _client(world, "boss")
    assert boss.get("/auth/me").json()["is_admin"] is True
    assert boss.get("/admin/overview").status_code == 200


def test_the_numbers(world):
    now = datetime.now(timezone.utc)
    with session_scope() as db:
        db.add_all([
            AiUsage(student_id=world["kid"], kind="ask", calls=2, cost_usd=0.01),
            AiUsage(student_id=world["kid"], kind="route", calls=1, cost_usd=0.002),
            AiUsage(student_id=world["kid"], kind="ask", cost_usd=5.0,
                    created_at=now - timedelta(days=30)),          # too old to count
            RouteLog(student_id=world["kid"], intent="progress", source="rule", cue="how am i doing",
                     action="card"),
            LimitRefusal(student_id=world["kid"], which="hour", kind="ask"),
        ])
        conv = Conversation(title="x", student_id=world["kid"])
        db.add(conv)
        db.flush()
        db.add_all([
            Message(conversation_id=conv.id, role="assistant", content="a",
                    retrieval_trace={"total_ms": 1200.0}),
            Message(conversation_id=conv.id, role="assistant", content="b",
                    retrieval_trace={"total_ms": 9000.0, "abstained": "below_threshold"}),
        ])
    d = _client(world, "boss").get("/admin/overview").json()

    kid = next(t for t in d["students"]["top"] if t["email"] == f"kid-{world['tag']}@example.com")
    assert kid["requests"] == 2 and kid["cost_usd"] == pytest.approx(0.012)
    assert d["spend"]["today_usd"] >= 0.012
    assert any(k["kind"] == "route" for k in d["spend"]["by_kind"])
    assert any(r["intent"] == "progress" and r["source"] == "rule" for r in d["routing"])
    assert any(r["which"] == "hour" for r in d["limits"]["refusals"])
    assert d["answers"]["answers"] >= 2 and d["answers"]["abstained"] >= 1
    assert any(x["ms"] == 9000 for x in d["answers"]["slowest"])
    assert set(d["waiting"]) == {"answer_reports", "question_flags", "failed_uploads"}


def test_the_front_door_logs_the_route_but_never_the_message(world):
    kid = _client(world, "kid")
    secret = f"my secret words {world['tag']}"
    kid.post("/assistant", json={"message": f"how am i doing ({secret})"})
    with session_scope() as db:
        rows = db.scalars(select(RouteLog).where(RouteLog.student_id == world["kid"])).all()
    assert [(r.intent, r.source, r.action) for r in rows] == [("progress", "rule", "say")]
    assert all(secret not in (r.cue or "") for r in rows)


def test_a_limit_that_stops_a_student_is_recorded(world, monkeypatch):
    monkeypatch.setattr(get_settings(), "ai_requests_per_hour", 1)
    with session_scope() as db:
        db.add(AiUsage(student_id=world["kid"], kind="ask"))
    r = _client(world, "kid").post("/chat/ask", json={"question": "what is emf"})
    assert r.status_code == 429
    with session_scope() as db:
        rows = db.scalars(select(LimitRefusal).where(LimitRefusal.student_id == world["kid"])).all()
    assert [(r.which, r.kind) for r in rows] == [("hour", "ask")]
