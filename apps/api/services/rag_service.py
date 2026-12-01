"""The Milestone 1 pipeline, end to end.

    question
       -> query preparation (filler stripping, optional LLM rewrite)
       -> curriculum routing / metadata filters
       -> hybrid retrieval (pgvector + full-text)
       -> reciprocal rank fusion
       -> reranking
       -> context construction
       -> LLM
       -> citation validation

Each stage is a plain function call, and the trace records what every stage
did. When an answer is wrong, the trace says whether retrieval missed the
passage or the model ignored it -- that distinction is most of debugging a RAG
system, and it is very hard to recover after the fact.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace

from sqlalchemy.orm import Session

from ai.embeddings.provider import get_embedding_provider
from ai.generation.answer import GroundedAnswer, build_answer
from ai.generation.llm import LLMError, get_llm
from ai.prompts.grounded_answer import (
    INSUFFICIENT_EVIDENCE,
    SYSTEM_PROMPT,
    build_messages,
)
from ai.retrieval.hybrid import (
    RetrievalFilters,
    hybrid_search,
    reciprocal_rank_fusion,
)
from ai.retrieval.intent import detect as detect_intent
from ai.retrieval.query import prepare_query
from ai.retrieval.rerank import get_reranker
from ai.tutor import lesson as lessons
from ai.tutor import socratic
from ai.tutor import mixups, pitch
from ai.tutor.conversation import Turn, standalone_question
from apps.api.config import settings
from apps.api.curriculum import SourceKind

log = logging.getLogger(__name__)


@dataclass
class AskResult:
    answer: GroundedAnswer
    trace: dict
    # Typo fixes applied to the question, so the interface can tell the
    # student what was actually searched for.
    corrections: list = field(default_factory=list)
    corrected_question: str | None = None
    # A follow-up as it was searched ("why is that?" -> "why is the field
    # zero inside a conductor?"), so the student can see what "that" was
    # taken to mean -- and say so when it was taken wrongly.
    searched_as: str | None = None
    # A known mistake the student's message stated, corrected in the answer.
    misconception: mixups.MixUp | None = None
    # How the answer was pitched to the student's record, and why.
    pitch: pitch.Pitch = pitch.AS_FOR_ANYONE
    # "Teach me ...": the answer as lesson steps, when one was asked for and
    # the model kept to the format. The passages it stands on, so feedback
    # on the student's own explanation can be checked against the same.
    lesson: lessons.Lesson | None = None
    chunk_ids: list = field(default_factory=list)
    # "Work it out": the plan of questions, when one was asked for and the
    # model kept to the format.
    socratic_plan: socratic.Plan | None = None


def _shown_mix_up(spotted, grounded: bool, pitched: pitch.Pitch):
    """The mix-up to show for the message, if any.

    Not without sources behind the correction: then it is the model's
    opinion. Not when it is a mistake the pitch note already names as one
    the student repeats in quizzes: "What is capacitance?" was once shown
    as stating that mistake, because the model had just been told about it.
    Either way it stays in the trace.
    """
    if spotted is None or not grounded:
        return None
    if spotted.slug and spotted.slug in pitched.repeated:
        return None
    return spotted


def lead_concepts(db: Session, chunk_ids: list) -> list:
    """The concepts an answer is about: those tagged on the best passage
    that has any. Several passages can span several topics; the best one is
    what the answer leads with."""
    from sqlalchemy import select

    from apps.api.curriculum import chunk_concepts

    rows = db.execute(
        select(chunk_concepts.c.chunk_id, chunk_concepts.c.concept_id)
        .where(chunk_concepts.c.chunk_id.in_(chunk_ids))
    ).all() if chunk_ids else []
    by_chunk: dict = {}
    for chunk_id, concept_id in rows:
        by_chunk.setdefault(chunk_id, []).append(concept_id)
    return next((by_chunk[c] for c in chunk_ids if c in by_chunk), [])


def _pitch(db: Session, student_id, chunk_ids: list) -> pitch.Pitch:
    """The pitch for the topic the answer is about."""
    from sqlalchemy import select

    from apps.api.curriculum import Concept
    from apps.api.services.mastery_service import estimates_for
    from apps.api.services.misconception_service import mistake_summary

    concept_ids = lead_concepts(db, chunk_ids)
    if not concept_ids:
        return pitch.AS_FOR_ANYONE

    concepts = {c.id: c for c in db.scalars(select(Concept).where(Concept.id.in_(concept_ids)))}
    found = estimates_for(db, student_id, concept_ids)
    slugs = {c.slug for c in concepts.values()}
    repeated = [r for r in mistake_summary(db, student_id)["repeated"]
                if r["concept_slug"] in slugs]
    chosen = pitch.choose({concepts[cid].name: est for cid, est in found.items()},
                          [r["mistake"] for r in repeated])
    return replace(chosen, repeated=tuple(r["slug"] for r in repeated))


def resolve_follow_up(question: str, history: list[Turn]) -> str | None:
    """"Quiz me on this" as the full request it stands for, or None.

    For the learning modes, which need the topic before deciding whether to
    search at all. Same rewrite as a follow-up question gets in ask().
    """
    try:
        llm = get_llm()
    except LLMError:
        return None
    return standalone_question(llm, history, question)


def ask(
    db: Session,
    question: str,
    filters: RetrievalFilters | None = None,
    history: list[Turn] | None = None,
    search_as: str | None = None,
    watch_for_mixups: bool = True,
    student_id=None,
    lesson_topic: str | None = None,
    socratic_question: str | None = None,
) -> AskResult:
    started = time.perf_counter()
    trace: dict = {"stages": {}}
    filters = filters or RetrievalFilters()
    # Only this student's uploads, never another's. A caller that names no
    # student gets whoever the request belongs to.
    if filters.student_id is None:
        from apps.api.student import active_student_id

        filters = replace(filters, student_id=student_id or active_student_id())

    llm = None
    try:
        llm = get_llm()
    except LLMError as exc:
        # Retrieval still works without a model; the caller gets a clear error
        # instead of a fabricated answer.
        log.warning("LLM unavailable: %s", exc)
        trace["llm_error"] = str(exc)

    # --- 0. Follow-ups ---------------------------------------------------
    # Only when there are earlier turns: a first question costs no extra
    # call and runs exactly as it did before conversations existed.
    standalone = None
    if history:
        t0 = time.perf_counter()
        standalone = standalone_question(llm, history, question)
        trace["stages"]["follow_up"] = {
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "history_messages": len(history),
            "searched_as": standalone,
        }
    # search_as: the caller already knows what to search for -- a revision
    # request searches for its topic, not for the wording of the request,
    # which once went through the spelling fixer as if the student typed it.
    search_question = search_as or standalone or question

    # --- 1. Query preparation --------------------------------------------
    t0 = time.perf_counter()
    prepared = prepare_query(search_question, llm=llm, db=db, student_id=filters.student_id)
    # What kind of answer is wanted -- a formula, or an explanation?
    intent = detect_intent(prepared.corrected or question)
    trace["stages"]["query_preparation"] = {
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "original": prepared.original,
        "lexical": prepared.lexical,
        "semantic": prepared.semantic,
        "rewritten": prepared.rewritten,
        "corrections": prepared.corrections,
        "wants_notation": intent.wants_notation,
        "intent_signals": list(intent.signals),
    }

    # --- 2. Retrieval -----------------------------------------------------
    #
    # The student's own notes come first. They are what their teacher set
    # and what the exam will follow -- a school's material may use different
    # notation or stress different cases than the textbook. The built-in
    # chapters exist for what those notes do not cover, so they are a
    # fallback rather than a competitor.
    #
    # Two stages, not one ranking with a thumb on the scale. Searching both
    # pools together and boosting the student's material still lets a
    # confident textbook passage beat a merely good one from their own
    # notes, which is the wrong answer to "explain what my teacher taught".
    t0 = time.perf_counter()
    embedding = get_embedding_provider().embed_query(prepared.semantic)

    own = hybrid_search(
        db,
        query=prepared.lexical,
        query_embedding=embedding,
        filters=replace(filters, source_kinds=[SourceKind.student_upload.value]),
        wants_notation=intent.wants_notation,
    )

    # Is the student's own material good enough on its own? Cosine
    # similarity is used rather than the fused or reranked score because it
    # is absolute: fusion and reranking are both relative to the candidate
    # set, so a pool of uniformly poor matches still produces a confident
    # looking top result.
    best_own = max((c.vector_score or 0.0 for c in own), default=0.0)
    sufficient = bool(own) and best_own >= settings.own_material_threshold

    candidates = own
    used_fallback = False
    if not sufficient:
        used_fallback = True
        platform = hybrid_search(
            db,
            query=prepared.lexical,
            query_embedding=embedding,
            filters=replace(filters, source_kinds=[SourceKind.platform.value]),
            wants_notation=intent.wants_notation,
        )
        candidates = reciprocal_rank_fusion([own, platform], k=settings.rrf_k)

    trace["stages"]["retrieval"] = {
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "candidates": len(candidates),
        "own_material": len(own),
        "best_own_similarity": round(best_own, 4),
        "own_material_sufficient": sufficient,
        "used_builtin_fallback": used_fallback,
        "vector_hits": sum(1 for c in candidates if c.vector_rank),
        "keyword_hits": sum(1 for c in candidates if c.keyword_rank),
        "both": sum(1 for c in candidates if c.vector_rank and c.keyword_rank),
        "notation_hits": sum(1 for c in candidates if c.notation_rank),
        "filters": {
            "document_ids": [str(d) for d in filters.document_ids],
            "subject": filters.subject,
            "grade": filters.grade,
        },
    }

    if not candidates:
        return AskResult(
            answer=GroundedAnswer(
                answer=INSUFFICIENT_EVIDENCE, grounded=False, retrieved_count=0
            ),
            trace=_finish(trace, started, abstained="no_candidates"),
            corrections=prepared.corrections,
            corrected_question=prepared.corrected,
            searched_as=standalone,
        )

    # --- 3. Reranking ------------------------------------------------------
    t0 = time.perf_counter()
    top = get_reranker().rerank(
        prepared.original,
        candidates,
        settings.rerank_top_n,
        wants_notation=intent.wants_notation,
    )
    top = [c for c in top if c.score >= settings.min_context_score]
    trace["stages"]["reranking"] = {
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "kept": len(top),
        "reranker": type(get_reranker()).__name__,
        "top_sources": [
            {
                "document": c.document_title,
                "page": c.page_label,
                "score": round(c.score, 4),
                "vector_rank": c.vector_rank,
                "keyword_rank": c.keyword_rank,
                "notation": round(c.notation_score, 3),
                "source": c.source_kind,
            }
            for c in top
        ],
    }

    if not top:
        return AskResult(
            answer=GroundedAnswer(
                answer=INSUFFICIENT_EVIDENCE,
                grounded=False,
                retrieved_count=len(candidates),
            ),
            trace=_finish(trace, started, abstained="below_threshold"),
            corrections=prepared.corrections,
            corrected_question=prepared.corrected,
            searched_as=standalone,
        )

    # --- 4. Generation -----------------------------------------------------
    if llm is None:
        raise LLMError(
            trace.get("llm_error", "No language model is configured.")
        )

    # Known mistakes for these passages' topics, to correct if the message
    # states one. Not for a request the student did not write (a revision
    # summary): there is no student sentence to find a mistake in.
    offered = mixups.offered_for(db, [c.chunk_id for c in top]) if watch_for_mixups else []
    # Pitched to the student's record on the topic, when there is enough
    # of one; otherwise exactly as for anyone.
    pitched = _pitch(db, student_id, [c.chunk_id for c in top]) if student_id else pitch.AS_FOR_ANYONE
    trace["stages"]["pitch"] = {"level": pitched.level, "note": pitched.note}
    extra = "\n\n".join(
        part for part in (
            pitched.instruction,
            mixups.instruction(offered) if offered else None,
        ) if part
    ) or None

    if socratic_question:
        return _socratic(llm, socratic_question, top, pitched, trace, started, prepared,
                         standalone)

    if lesson_topic:
        return _lesson(llm, lesson_topic, top, pitched, trace, started, prepared, standalone,
                       offered=mixups.offered_for(db, [c.chunk_id for c in top]))

    t0 = time.perf_counter()
    raw = llm.complete(
        system=SYSTEM_PROMPT,
        # The student's words, not the rewrite: "more simply" is an
        # instruction about the answer, and the rewrite travels alongside.
        messages=build_messages(
            question if (history or search_as) else prepared.original, top,
            history=history, standalone=standalone,
            extra=extra,
        ),
    )
    trace["stages"]["generation"] = {
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "model": llm.model,
        "sources_in_context": len(top),
    }
    raw, spotted = mixups.read_label(raw, offered)
    # Kept in the trace, which is saved with the message: how often this
    # is right decides whether it ever counts towards progress.
    trace["stages"]["mix_up"] = {
        "offered": [m.slug for m in offered],
        "spotted": spotted.slug if spotted else None,
    }

    # --- 5. Citation validation -------------------------------------------
    answer = build_answer(raw, top)
    trace["stages"]["citations"] = {
        "cited": answer.used_source_count,
        "offered": len(top),
        "grounded": answer.grounded,
    }

    return AskResult(
        answer=answer,
        trace=_finish(trace, started),
        corrections=prepared.corrections,
        corrected_question=prepared.corrected,
        searched_as=standalone,
        # Only alongside an answer that stands on the sources: a correction
        # with no citation behind it is the model's opinion.
        misconception=_shown_mix_up(spotted, answer.grounded, pitched),
        pitch=pitched,
        # Every passage the model was given, cited or not: what the answer
        # can be checked against (ai/evaluation/answer_eval.py).
        chunk_ids=[c.chunk_id for c in top],
    )


# Figures listed to the lesson's visual step: more is a list to wade through.
MAX_LESSON_FIGURES = 6


def _lesson(llm, topic, top, pitched, trace, started, prepared, standalone, offered) -> AskResult:
    """Write the lesson steps from the passages already found and ranked.

    Checked for citations as one text, then split: a lesson whose sections
    could not be found falls back to being an ordinary answer, rather than
    showing the student a page of tags.
    """
    from ai.prompts.grounded_answer import format_context

    content = f"Sources:\n\n{format_context(top)}\n\n---\n\n"
    if pitched.instruction:
        content += pitched.instruction + "\n\n"
    from ai.ingestion.figures import labels_in
    mentioned = list(dict.fromkeys(f for c in top for f in labels_in(c.content)))
    content += lessons.instruction(topic, offered, mentioned[:MAX_LESSON_FIGURES])

    t0 = time.perf_counter()
    raw = llm.complete(system=SYSTEM_PROMPT, messages=[{"role": "user", "content": content}],
                       max_tokens=2000)
    trace["stages"]["generation"] = {
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "model": llm.model,
        "sources_in_context": len(top),
        "lesson": True,
    }
    answer = build_answer(raw, top)
    lesson = lessons.split(answer.answer, offered) if answer.grounded else None
    if lesson is not None and not lesson.steps:
        lesson = None
    if lesson is not None:
        answer = replace(answer, answer=lessons.as_text(lesson))
    trace["stages"]["lesson"] = {
        "steps": [key for key, _, _ in lesson.steps] if lesson else [],
        "misconception": lesson.misconception.slug if lesson and lesson.misconception else None,
        "check": lesson.check if lesson else None,
    }
    trace["stages"]["citations"] = {
        "cited": answer.used_source_count, "offered": len(top), "grounded": answer.grounded,
    }
    return AskResult(
        answer=answer,
        trace=_finish(trace, started),
        corrections=prepared.corrections,
        corrected_question=prepared.corrected,
        searched_as=standalone,
        pitch=pitched,
        lesson=lesson,
        chunk_ids=[c.chunk_id for c in top],
    )


def _socratic(llm, question, top, pitched, trace, started, prepared, standalone) -> AskResult:
    """Plan the chain of questions from the passages already found.

    Checked for citations as one text, then split. A plan that does not
    stand on the sources, or not in the form asked for, is not used: the
    student is told the material does not cover it, never led along an
    invented chain.
    """
    from ai.prompts.grounded_answer import format_context

    content = f"Sources:\n\n{format_context(top)}\n\n---\n\n"
    if pitched.instruction:
        content += pitched.instruction + "\n\n"
    content += socratic.instruction(question)

    t0 = time.perf_counter()
    raw = llm.complete(system=SYSTEM_PROMPT, messages=[{"role": "user", "content": content}],
                       max_tokens=1500)
    trace["stages"]["generation"] = {
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "model": llm.model,
        "sources_in_context": len(top),
        "socratic": True,
    }
    answer = build_answer(raw, top)
    plan = socratic.split(answer.answer) if answer.grounded else None
    if plan is None:
        answer = replace(answer, answer=INSUFFICIENT_EVIDENCE, grounded=False, citations=[],
                         used_source_count=0)
    trace["stages"]["socratic"] = {"steps": len(plan.steps) if plan else 0}
    trace["stages"]["citations"] = {
        "cited": answer.used_source_count, "offered": len(top), "grounded": answer.grounded,
    }
    return AskResult(
        answer=answer,
        trace=_finish(trace, started),
        corrections=prepared.corrections,
        corrected_question=prepared.corrected,
        searched_as=standalone,
        pitch=pitched,
        chunk_ids=[c.chunk_id for c in top],
        socratic_plan=plan,
    )


def _finish(trace: dict, started: float, abstained: str | None = None) -> dict:
    trace["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    if abstained:
        trace["abstained"] = abstained
    return trace
