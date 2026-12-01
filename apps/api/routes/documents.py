"""Document endpoints: upload, list, inspect, delete."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ai.ingestion import PIPELINE_VERSION
from ai.ingestion.scan import UploadRefused
from ai.ingestion.scan import check as scan_upload
from apps.api.curriculum import SourceKind
from ai.ingestion.extract import SUPPORTED_SUFFIXES
from apps.api.config import settings
from apps.api.db import get_db
from apps.api.models import Document, DocumentChunk, IngestStatus, stored_file
from apps.api.schemas import DocumentOut
from apps.api.services.ingestion_service import compute_checksum, ingest_document
from apps.api.student import active_student_id

log = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

CHUNK_BYTES = 1024 * 1024


def _visible(db: Session, document_id: uuid.UUID, *, own_only: bool = False) -> Document:
    """The document, if this student may see it: their own upload, or (unless
    own_only) a platform chapter. Anyone else's is "no such document" -- a
    403 would confirm it exists."""
    document = db.get(Document, document_id)
    if document is not None:
        mine = document.student_id == active_student_id()
        platform = document.source_kind == SourceKind.platform.value
        if mine or (platform and not own_only):
            return document
    raise HTTPException(status_code=404, detail="No such document.")


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    subject: str | None = Form(default=None),
    grade: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"{suffix or 'That file type'} is not supported. "
                f"Upload a PDF, .txt or .md file."
            ),
        )

    # This student's share of the server, before reading a byte.
    count, used = db.execute(
        select(func.count(), func.coalesce(func.sum(Document.byte_size), 0))
        .where(Document.student_id == active_student_id(),
               Document.source_kind == SourceKind.student_upload.value)
    ).one()
    if count >= settings.max_uploads_per_student:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(f"You have {count} files, the most allowed. "
                    "Remove one you no longer need, then upload again."),
        )
    room = settings.max_upload_storage_mb * 1024 * 1024 - used

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document_id = uuid.uuid4()
    destination = upload_dir / f"{document_id}{suffix}"

    # Stream to disk so a large PDF never sits fully in memory, and enforce
    # the size cap as we go rather than after the fact.
    limit = settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with destination.open("wb") as out:
            while block := await file.read(CHUNK_BYTES):
                written += len(block)
                if written > limit:
                    out.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"That file is over the {settings.max_upload_mb} MB limit.",
                    )
                out.write(block)
    finally:
        await file.close()

    if written == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="That file is empty.")
    if written > room:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(f"Your uploads would go over {settings.max_upload_storage_mb} MB in all. "
                    "Remove a file you no longer need, then upload again."),
        )

    # Is it safe and sensible to read? Off the event loop: opening a PDF
    # takes a moment, and other students' requests should not wait on it.
    from starlette.concurrency import run_in_threadpool

    try:
        await run_in_threadpool(scan_upload, destination)
    except UploadRefused as exc:
        destination.unlink(missing_ok=True)
        log.info("Upload refused for %s: %s", filename, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    checksum = compute_checksum(destination)
    # Same file AND same pipeline. Matching on the checksum alone meant that
    # after a pipeline change, re-uploading a file returned the stale record
    # and skipped processing -- the document showed "ready" while its new
    # fields sat empty.
    duplicate = db.scalar(
        select(Document).where(
            Document.checksum == checksum,
            # The same file uploaded by someone else is theirs, not this
            # student's: each upload is only ever its owner's.
            Document.student_id == active_student_id(),
            Document.status == IngestStatus.ready,
            Document.pipeline_version == PIPELINE_VERSION,
        )
    )
    if duplicate is not None:
        destination.unlink(missing_ok=True)
        return duplicate

    document = Document(
        id=document_id,
        title=(title or Path(filename).stem).strip()[:500],
        filename=filename,
        content_type=file.content_type or "application/octet-stream",
        storage_path=str(destination),
        byte_size=written,
        checksum=checksum,
        subject=(subject or None),
        grade=(grade or None),
        student_id=active_student_id(),
        status=IngestStatus.pending,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    background.add_task(ingest_document, document.id)
    return document


@router.get("", response_model=list[DocumentOut])
def list_documents(
    include_platform: bool = False, db: Session = Depends(get_db)
):
    """The student's own uploads.

    Platform content -- the NCERT chapters loaded once for everybody -- is
    excluded. It is background knowledge the assistant draws on, not a file
    the student manages, and listing it beside their own uploads invited
    them to delete the shared corpus. `include_platform` exists for
    administrative tooling.
    """
    mine = Document.student_id == active_student_id()
    query = select(Document).order_by(Document.created_at.desc())
    if include_platform:
        query = query.where(mine | (Document.source_kind == SourceKind.platform.value))
    else:
        query = query.where(mine, Document.source_kind == SourceKind.student_upload.value)
    return db.scalars(query).all()


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    return _visible(db, document_id)


@router.post("/{document_id}/reingest", response_model=DocumentOut)
def reingest(
    document_id: uuid.UUID,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Re-run ingestion, e.g. after changing the chunking settings."""
    document = _visible(db, document_id, own_only=True)
    if not stored_file(document.storage_path).exists():
        raise HTTPException(status_code=410, detail="The original file is no longer on disk.")

    document.status = IngestStatus.pending
    document.error = None
    db.commit()
    db.refresh(document)

    background.add_task(ingest_document, document.id)
    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    document = _visible(db, document_id)
    if document.source_kind == SourceKind.platform.value:
        # Shared across every student; removing it is a corpus operation,
        # not something one person's Remove button should do.
        raise HTTPException(
            status_code=403,
            detail="Built-in course material cannot be removed.",
        )

    stored_file(document.storage_path).unlink(missing_ok=True)
    db.delete(document)  # chunks cascade
    db.commit()


@router.get("/{document_id}/chunks")
def list_chunks(
    document_id: uuid.UUID,
    limit: int = 20,
    offset: int = 0,
    db: Session = Depends(get_db),
):
    """Inspect how a document was split. Useful when tuning chunk settings."""
    _visible(db, document_id)

    total = db.scalar(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
    )
    rows = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .limit(min(limit, 100))
        .offset(offset)
    ).all()

    return {
        "total": total,
        "chunks": [
            {
                "id": str(c.id),
                "index": c.chunk_index,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "section": c.section,
                "word_count": c.word_count,
                "content": c.content,
            }
            for c in rows
        ],
    }
