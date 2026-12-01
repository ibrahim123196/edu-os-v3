"""Milestone 8: the admin page's numbers. Read-only; no AI.

One query per section, over tables that already exist. Days are India's
days, like the spending limit. "Recent" is the last 7 days.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import text
from sqlalchemy.orm import Session

from apps.api.ai_limits import INDIA

RECENT_DAYS = 7
SPEND_DAYS = 14


def _rows(db: Session, sql: str, **params) -> list[dict]:
    return [dict(r._mapping) for r in db.execute(text(sql), params)]


def _one(db: Session, sql: str, **params) -> dict:
    return dict(db.execute(text(sql), params).one()._mapping)


def _num(value, places: int = 4):
    return None if value is None else round(float(value), places)


def overview(db: Session, settings) -> dict:
    now = datetime.now(timezone.utc)
    since = now - timedelta(days=RECENT_DAYS)
    tz = "Asia/Kolkata"  # the database's own clock rules, for grouping by India's day
    today_start = now.astimezone(INDIA).replace(hour=0, minute=0, second=0, microsecond=0)

    spend_days = _rows(db, """
        SELECT (created_at AT TIME ZONE :tz)::date AS day, count(*) AS requests,
               sum(calls) AS calls, sum(cost_usd) AS cost, bool_or(unpriced) AS unpriced
        FROM ai_usage WHERE created_at >= :start
        GROUP BY 1 ORDER BY 1 DESC""",
        tz=tz, start=today_start - timedelta(days=SPEND_DAYS - 1))
    today = next((d for d in spend_days if d["day"] == today_start.date()), None)
    by_kind = _rows(db, """
        SELECT kind, count(*) AS requests, sum(cost_usd) AS cost
        FROM ai_usage WHERE created_at >= :since GROUP BY kind ORDER BY 3 DESC""", since=since)

    students = _one(db, """
        SELECT count(*) AS accounts,
               count(*) FILTER (WHERE created_at >= :since) AS new,
               count(*) FILTER (WHERE last_login_at >= :since) AS logged_in
        FROM students WHERE email IS NOT NULL""", since=since)
    top = _rows(db, """
        SELECT s.display_name AS name, s.email, u.requests, u.cost, coalesce(a.answers, 0) AS answers
        FROM (SELECT student_id, count(*) AS requests, sum(cost_usd) AS cost
              FROM ai_usage WHERE created_at >= :since GROUP BY student_id) u
        JOIN students s ON s.id = u.student_id
        LEFT JOIN (SELECT student_id, count(*) AS answers FROM attempts
                   WHERE created_at >= :since GROUP BY student_id) a ON a.student_id = u.student_id
        ORDER BY u.cost DESC, u.requests DESC LIMIT 10""", since=since)

    routing = _rows(db, """
        SELECT intent, source, count(*) AS messages FROM route_log
        WHERE created_at >= :since GROUP BY intent, source ORDER BY 3 DESC""", since=since)

    answers = _one(db, """
        SELECT count(*) AS answers,
               count(*) FILTER (WHERE retrieval_trace->>'abstained' IS NOT NULL) AS abstained,
               count(*) FILTER (WHERE retrieval_trace->>'lesson_context' IS NOT NULL) AS lessons,
               count(*) FILTER (WHERE retrieval_trace->>'socratic_state' IS NOT NULL) AS work_it_out,
               percentile_cont(0.5) WITHIN GROUP (
                   ORDER BY (retrieval_trace->>'total_ms')::float) AS median_ms,
               percentile_cont(0.95) WITHIN GROUP (
                   ORDER BY (retrieval_trace->>'total_ms')::float) AS p95_ms
        FROM messages WHERE role = 'assistant' AND created_at >= :since""", since=since)
    slow = _rows(db, """
        SELECT m.created_at, (m.retrieval_trace->>'total_ms')::float AS ms, s.display_name AS name
        FROM messages m JOIN conversations c ON c.id = m.conversation_id
        JOIN students s ON s.id = c.student_id
        WHERE m.role = 'assistant' AND m.created_at >= :since
              AND m.retrieval_trace->>'total_ms' IS NOT NULL
        ORDER BY 2 DESC LIMIT 5""", since=since)

    quizzes = _one(db, """
        SELECT count(*) AS answers, count(DISTINCT student_id) AS students,
               avg(CASE WHEN is_correct THEN 1.0 ELSE 0.0 END) AS right
        FROM attempts WHERE created_at >= :since""", since=since)

    refusals = _rows(db, """
        SELECT which, count(*) AS times, count(DISTINCT student_id) AS students
        FROM limit_refusals WHERE created_at >= :since GROUP BY which ORDER BY 2 DESC""",
        since=since)

    errors = _rows(db, """
        SELECT created_at, method, path, error, "where" FROM server_errors
        WHERE created_at >= :since ORDER BY created_at DESC LIMIT 50""", since=since)

    waiting = _one(db, """
        SELECT (SELECT count(*) FROM answer_reports WHERE resolved_at IS NULL) AS answer_reports,
               (SELECT count(*) FROM question_flags WHERE resolved_at IS NULL) AS question_flags,
               (SELECT count(*) FROM documents
                WHERE status = 'failed' AND created_at >= :month) AS failed_uploads""",
        month=now - timedelta(days=30))

    return {
        "generated_at": now.isoformat(),
        "recent_days": RECENT_DAYS,
        "spend": {
            "budget_usd": settings.ai_daily_budget_usd,
            "today_usd": _num(today["cost"]) if today else 0.0,
            "days": [{"day": d["day"].isoformat(), "requests": d["requests"],
                      "calls": d["calls"] or 0, "cost_usd": _num(d["cost"]) or 0.0,
                      "unpriced": bool(d["unpriced"])} for d in spend_days],
            "by_kind": [{"kind": k["kind"], "requests": k["requests"],
                         "cost_usd": _num(k["cost"]) or 0.0} for k in by_kind],
        },
        "limits": {"per_hour": settings.ai_requests_per_hour,
                   "per_day": settings.ai_requests_per_day,
                   "refusals": refusals},
        "students": {**students,
                     "top": [{**t, "cost_usd": _num(t.pop("cost")) or 0.0} for t in top]},
        "routing": routing,
        "answers": {**{k: answers[k] for k in ("answers", "abstained", "lessons", "work_it_out")},
                    "median_ms": _num(answers["median_ms"], 0),
                    "p95_ms": _num(answers["p95_ms"], 0),
                    "slowest": [{"at": r["created_at"].isoformat(), "ms": _num(r["ms"], 0),
                                 "name": r["name"]} for r in slow]},
        "quizzes": {"answers": quizzes["answers"], "students": quizzes["students"],
                    "right": _num(quizzes["right"], 3)},
        "waiting": waiting,
        "errors": {"count": len(errors),
                   "latest": [{"at": e["created_at"].isoformat(), "method": e["method"],
                               "path": e["path"], "error": e["error"], "where": e["where"]}
                              for e in errors[:8]]},
    }
