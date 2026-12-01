"""Milestone 8: the admin page. Only accounts marked admin
(`python -m scripts.accounts admin --email ...`) can open it."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from apps.api.config import get_settings
from apps.api.db import get_db
from apps.api.services import admin_service
from apps.api.student import Student, current_or_none

router = APIRouter(prefix="/admin", tags=["admin"])


def require_admin(db: Session = Depends(get_db)) -> Student:
    """The logged-in admin. Anyone else gets 403 -- logged in or not, a
    stand-in from ACTIVE_STUDENT never counts as an admin."""
    student_id = current_or_none()
    student = db.get(Student, student_id) if student_id else None
    if student is None or not student.is_admin:
        raise HTTPException(status_code=403, detail="Only an admin can open this page.")
    return student


@router.get("/overview")
def overview(db: Session = Depends(get_db), _admin: Student = Depends(require_admin)):
    return admin_service.overview(db, get_settings())
