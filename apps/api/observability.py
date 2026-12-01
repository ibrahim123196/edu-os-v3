"""Milestone 8: what EduOS records about its own behaviour, for the admin page.

Most of it was already being kept for other reasons: every AI request and
its cost (ai_usage), every answer with its retrieval trace and timing
(messages.retrieval_trace), quiz answers, student reports. Two things were
not, and are recorded here:

- how the front door routed each message (route_log). The intent and how
  it was decided -- never the message itself: a child's words are kept
  in their chat, not copied into a log;
- each time a limit refused a student (limit_refusals), so a limit set too
  tight shows up as a number instead of as students quietly giving up.

Writing a record never fails the request it describes.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from apps.api.db import Base

log = logging.getLogger(__name__)


class RouteLog(Base):
    __tablename__ = "route_log"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True,
                                          default=uuid.uuid4)
    student_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("students.id", ondelete="CASCADE"),
        nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    intent: Mapped[str] = mapped_column(String(30), nullable=False)
    source: Mapped[str] = mapped_column(String(10), nullable=False)   # rule, ai, default
    # What decided it: the rule's matched words, or "ai". Not the message.
    cue: Mapped[str | None] = mapped_column(String(80))
    # What the page was told to do: ask, card, confirm, say, lesson...
    action: Mapped[str | None] = mapped_column(String(20))


class LimitRefusal(Base):
    __tablename__ = "limit_refusals"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True,
                                          default=uuid.uuid4)
    student_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("students.id", ondelete="CASCADE"),
        nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    which: Mapped[str] = mapped_column(String(20), nullable=False)    # hour, day, budget
    kind: Mapped[str] = mapped_column(String(30), nullable=False)     # ask, route...


def record(row: Base) -> None:
    """Save one record in its own short session; log and carry on if it fails."""
    from apps.api.db import SessionLocal

    try:
        with SessionLocal() as db:
            db.add(row)
            db.commit()
    except Exception:  # noqa: BLE001 -- bookkeeping never breaks a request
        log.warning("Could not record %s", type(row).__name__, exc_info=True)
