"""Milestone 9: production behaviour. Local database only."""

from __future__ import annotations

import uuid

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from apps.api import auth
from apps.api.config import Settings, get_settings
from apps.api.db import init_db, session_scope
from apps.api.main import app
from apps.api.production import ServerError, problems
from apps.api.student import Student

pytestmark = pytest.mark.integration


def test_every_response_has_the_browser_protections():
    r = TestClient(app).get("/")
    for header in ("x-content-type-options", "x-frame-options", "content-security-policy",
                   "referrer-policy"):
        assert header in r.headers, header
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert "strict-transport-security" not in r.headers       # local: no HTTPS yet


def test_https_only_once_in_production(monkeypatch):
    monkeypatch.setattr(get_settings(), "environment", "production")
    r = TestClient(app).get("/auth/me")
    assert r.headers["strict-transport-security"].startswith("max-age=")


def test_a_refused_request_still_gets_the_headers(monkeypatch):
    monkeypatch.setattr(get_settings(), "require_login", True)
    r = TestClient(app).get("/progress")
    assert r.status_code == 401 and "x-frame-options" in r.headers


# A route that fails, to see what the student and the Admin page get.
_boom = APIRouter()


@_boom.get("/_test/boom")
def _explode():
    raise ZeroDivisionError("a secret question the student typed")


app.include_router(_boom)


def test_an_unexpected_error_is_recorded_without_its_message():
    init_db()
    client = TestClient(app, raise_server_exceptions=False)
    r = client.get("/_test/boom")
    assert r.status_code == 500
    assert r.json() == {"detail": "Something went wrong on our side. Please try again."}
    with session_scope() as db:
        row = db.scalars(select(ServerError).where(ServerError.path == "/_test/boom")
                         .order_by(ServerError.created_at.desc())).first()
        assert row.error == "ZeroDivisionError" and "_explode" in row.where
        assert "secret" not in (row.where or "") and "secret" not in row.error
        db.execute(delete(ServerError).where(ServerError.path == "/_test/boom"))


def test_errors_show_on_the_admin_page(monkeypatch):
    init_db()
    monkeypatch.setattr(get_settings(), "require_login", True)
    auth.clear_cache()
    tag = uuid.uuid4().hex[:6]
    with session_scope() as db:
        boss = Student(id=uuid.uuid4(), display_name="boss", email=f"boss-{tag}@example.com",
                       is_admin=True, password_hash=auth.hash_password("correct horse"))
        db.add(boss)
        db.add(ServerError(method="GET", path=f"/x/{tag}", error="KeyError", where="a.py:1 f"))
    try:
        c = TestClient(app)
        c.post("/auth/login", json={"email": f"boss-{tag}@example.com", "password": "correct horse"})
        d = c.get("/admin/overview").json()
        assert any(e["path"] == f"/x/{tag}" for e in d["errors"]["latest"])
    finally:
        with session_scope() as db:
            db.execute(delete(ServerError).where(ServerError.path == f"/x/{tag}"))
            db.execute(delete(Student).where(Student.email == f"boss-{tag}@example.com"))


def test_health_says_503_when_the_database_is_down(monkeypatch):
    from apps.api.routes import health as health_route

    class Broken:
        def execute(self, *a, **k):
            raise RuntimeError("connection to db.secret-host.neon.tech refused")

    app.dependency_overrides[health_route.get_db] = lambda: Broken()
    try:
        monkeypatch.setattr(get_settings(), "environment", "production")
        monkeypatch.setattr(health_route.settings, "environment", "production")
        r = TestClient(app).get("/health")
        assert r.status_code == 503 and r.json()["database"] == "error"
        assert "secret-host" not in r.text
    finally:
        app.dependency_overrides.clear()
