"""Milestone 9: what changes when EduOS runs on a server for real students.

Three things, each switched on by ENVIRONMENT=production:

1. It refuses to start with a setting that is unsafe for real students:
   no API key, a local database, AI limits switched off. Better a server
   that will not start and says why than one that runs up a bill or
   cannot answer.
2. Every response carries the standard browser protections: the page
   cannot be put in someone else's frame, cannot load scripts from other
   sites, and is only ever reached over HTTPS once seen there.
3. Every request is logged in one line (method, path, status, time; never
   the query string, which can hold a student's words), and an unexpected
   error is recorded for the Admin page instead of only scrolling past in
   a log nobody is watching.
"""

from __future__ import annotations

import logging
import time
import traceback
import uuid
from datetime import datetime

from sqlalchemy import DateTime, String, Text, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from apps.api.db import Base

log = logging.getLogger("eduos.requests")

DEFAULT_DATABASE = "postgresql+psycopg://eduos:eduos@localhost:5432/eduos"


# --- 1. refusing an unsafe start ---------------------------------------------

def problems(settings) -> list[str]:
    """What is wrong for a production server, in words; empty if nothing."""
    found = []
    if settings.llm_provider == "anthropic" and not settings.anthropic_api_key:
        found.append("ANTHROPIC_API_KEY is not set, so no question could be answered.")
    if settings.llm_provider == "echo":
        found.append("LLM_PROVIDER=echo answers with a test stand-in, not the tutor.")
    url = settings.database_url
    if url == DEFAULT_DATABASE or any(h in url for h in ("@localhost", "@127.0.0.1")):
        found.append("DATABASE_URL points at a local database, not the real one (Neon).")
    if settings.ai_daily_budget_usd <= 0:
        found.append("AI_DAILY_BUDGET_USD is off (0): nothing would cap the daily API bill.")
    if settings.ai_requests_per_hour <= 0 or settings.ai_requests_per_day <= 0:
        found.append("AI_REQUESTS_PER_HOUR / AI_REQUESTS_PER_DAY are off (0): one student "
                     "could use the whole budget.")
    return found


def check_or_stop(settings) -> None:
    if settings.environment != "production":
        return
    found = problems(settings)
    if found:
        raise RuntimeError("EduOS will not start in production:\n  - " + "\n  - ".join(found))


# --- 2 and 3. headers, the request log, unexpected errors ---------------------

# The page is one file with its own inline script and styles, and loads
# nothing from anywhere else; this says so to the browser.
CONTENT_POLICY = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                  "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                  "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; "
                  "form-action 'self'; object-src 'none'")


def security_headers(production: bool) -> list[tuple[bytes, bytes]]:
    headers = [
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"same-origin"),
        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
        (b"content-security-policy", CONTENT_POLICY.encode()),
    ]
    if production:
        # Once a browser has seen EduOS over HTTPS, never plain HTTP again.
        headers.append((b"strict-transport-security", b"max-age=31536000; includeSubDomains"))
    return headers


class SecurityAndLogMiddleware:
    """Adds the headers above to every response and logs one line per request."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from apps.api.config import get_settings

        extra = security_headers(get_settings().environment == "production")
        started = time.perf_counter()
        status = {"code": 500}

        async def sending(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                have = {k.lower() for k, _ in message.get("headers", [])}
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + [
                    (k, v) for k, v in extra if k not in have]
            await send(message)

        try:
            await self.app(scope, receive, sending)
        finally:
            path = scope.get("path", "")
            if not path.startswith("/static/"):
                log.info("%s %s %s %dms", scope.get("method"), path, status["code"],
                         (time.perf_counter() - started) * 1000)


class ServerError(Base):
    """An error nobody expected, for the Admin page."""

    __tablename__ = "server_errors"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True,
                                          default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    method: Mapped[str] = mapped_column(String(10), nullable=False)
    path: Mapped[str] = mapped_column(String(300), nullable=False)
    error: Mapped[str] = mapped_column(String(200), nullable=False)    # the exception's type
    # Where in the code: the last few frames, no values from them.
    where: Mapped[str | None] = mapped_column(Text)
    student_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))


async def on_unexpected_error(request, exc):
    """The student gets a plain message; the Admin page gets a record."""
    from starlette.responses import JSONResponse

    from apps.api.observability import record
    from apps.api.student import current_or_none

    log.exception("Unexpected error on %s %s", request.method, request.url.path)
    frames = traceback.extract_tb(exc.__traceback__)[-4:]
    where = " <- ".join(f"{f.filename.rsplit('/', 1)[-1].rsplit(chr(92), 1)[-1]}:{f.lineno} "
                        f"{f.name}" for f in reversed(frames))
    record(ServerError(method=request.method, path=request.url.path[:300],
                       error=type(exc).__name__[:200], where=where[:2000],
                       student_id=current_or_none()))
    return JSONResponse({"detail": "Something went wrong on our side. Please try again."},
                        status_code=500)
