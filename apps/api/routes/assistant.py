"""Milestone 7: the front door. One message in; the workflow it is for."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from apps.api.db import get_db
from apps.api.services import assistant_service
from apps.api.student import active_student_id

router = APIRouter(prefix="/assistant", tags=["assistant"])


class Message(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


@router.post("")
def route_message(payload: Message, db: Session = Depends(get_db)):
    """Which workflow a message is for, and what to show.

    Free unless the rules cannot place it; then a small AI call decides,
    counted against the student's limits like any other.
    """
    student_id = active_student_id()

    def charge() -> None:
        from apps.api import ai_limits
        from apps.api.config import get_settings
        from apps.api.db import SessionLocal

        with SessionLocal() as s:
            row = ai_limits.reserve(s, student_id, "route", get_settings())
        ai_limits._current.set(row)  # the routing call's tokens go on this row

    def llm():
        from ai.generation.llm import get_llm

        return get_llm()

    out = assistant_service.handle(db, student_id, payload.message.strip(),
                                   get_llm=llm, charge=charge)
    # How it was routed, for the admin page (never the message itself).
    from apps.api.observability import RouteLog, record

    record(RouteLog(student_id=student_id, intent=out["intent"], source=out["source"],
                    cue=(out.get("cue") or "")[:80] or None, action=out["action"]["kind"]))
    return out
