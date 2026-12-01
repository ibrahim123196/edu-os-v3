"""Milestone 9: what production refuses to start with."""

import pytest

from apps.api.config import Settings
from apps.api.production import check_or_stop, problems

GOOD = dict(environment="production", llm_provider="anthropic", anthropic_api_key="sk-x",
            database_url="postgresql+psycopg://u:p@ep-cool.ap-southeast-1.aws.neon.tech/db",
            ai_daily_budget_usd=2.0, ai_requests_per_hour=30, ai_requests_per_day=150)


def test_good_settings_start():
    assert problems(Settings(**GOOD)) == []
    check_or_stop(Settings(**GOOD))


@pytest.mark.parametrize("change, words", [
    ({"anthropic_api_key": None}, "ANTHROPIC_API_KEY"),
    ({"llm_provider": "echo"}, "echo"),
    ({"database_url": "postgresql+psycopg://eduos:eduos@localhost:5432/eduos"}, "local database"),
    ({"ai_daily_budget_usd": 0}, "AI_DAILY_BUDGET_USD"),
    ({"ai_requests_per_hour": 0}, "AI_REQUESTS_PER_HOUR"),
])
def test_unsafe_settings_stop_it_and_say_why(change, words):
    s = Settings(**{**GOOD, **change})
    with pytest.raises(RuntimeError, match=words):
        check_or_stop(s)


def test_a_local_install_is_never_stopped():
    check_or_stop(Settings(**{**GOOD, "environment": "local", "anthropic_api_key": None}))


def test_no_other_origins_once_deployed():
    assert Settings(environment="production").allowed_origins() == []
    assert "http://localhost:8000" in Settings(environment="local").allowed_origins()
    assert Settings(environment="production", cors_origins=["https://x.in"]).allowed_origins() == [
        "https://x.in"]


def test_a_file_saved_on_windows_is_found_on_a_server(tmp_path, monkeypatch):
    from apps.api.config import get_settings
    from apps.api.models import stored_file

    monkeypatch.setattr(get_settings(), "upload_dir", str(tmp_path))
    (tmp_path / "1234.pdf").write_bytes(b"%PDF-")
    assert stored_file("storage\\uploads\\1234.pdf") == tmp_path / "1234.pdf"
    assert stored_file("./storage/uploads/1234.pdf") == tmp_path / "1234.pdf"
    here = tmp_path / "elsewhere.pdf"
    here.write_bytes(b"x")
    assert stored_file(str(here)) == here          # a path that works is kept
