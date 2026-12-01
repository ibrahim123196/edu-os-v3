"""Milestone 8: the paid evals end to end, with stand-in models. Local only."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid

import pytest
from sqlalchemy import delete

from ai.evaluation import answer_eval, question_eval
from ai.generation import usage
from ai.retrieval.rerank import NoOpReranker
from apps.api.config import settings
from apps.api.db import init_db, session_scope
from apps.api.models import Document, DocumentChunk, IngestStatus
from apps.api.services import rag_service

pytestmark = pytest.mark.integration
PASSAGE = "The emf of a cell is the potential difference between its terminals with no current."


def _vector(text):
    v = [0.0] * settings.embedding_dim
    for w in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % len(v)] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Embedder:
    def embed_query(self, text):
        return _vector(text)


class Answerer:
    model = "claude-haiku-4-5"

    def complete(self, system, messages, max_tokens=None, temperature=None):
        usage.record(self.model, 4000, 500)
        return "Your textbook explains emf using cells [S1]."


class Judge:
    model = "claude-sonnet-5-5"

    def __init__(self, reply):
        self.reply, self.seen = reply, []

    def complete(self, system, messages, max_tokens=None, temperature=None):
        usage.record(self.model, 5000, 300)
        self.seen.append(messages[0]["content"])
        return json.dumps(self.reply)


@pytest.fixture
def world(monkeypatch, tmp_path):
    init_db()
    with session_scope() as db:
        doc = Document(title=f"Eval notes {uuid.uuid4().hex[:6]}", filename="e.txt",
                       content_type="text/plain", storage_path="x", byte_size=1,
                       status=IngestStatus.ready, source_kind="platform")
        db.add(doc)
        db.flush()
        db.add(DocumentChunk(document_id=doc.id, chunk_index=0, page_start=14, page_end=14,
                             word_count=14, content=PASSAGE, embedding=_vector(PASSAGE)))
        doc_id = doc.id
    monkeypatch.setattr(rag_service, "get_llm", lambda *a, **k: Answerer())
    monkeypatch.setattr(rag_service, "get_embedding_provider", lambda: Embedder())
    monkeypatch.setattr(rag_service, "get_reranker", lambda: NoOpReranker())
    monkeypatch.setattr(settings, "enable_query_rewriting", False)
    monkeypatch.setattr(settings, "enable_spelling_correction", False)
    monkeypatch.setattr(answer_eval, "RESULTS", tmp_path)
    monkeypatch.setattr(question_eval, "RESULTS", tmp_path)
    yield tmp_path
    with session_scope() as db:
        db.execute(delete(Document).where(Document.id == doc_id))


def test_an_answer_run_judges_reports_costs_and_saves(world, monkeypatch, capsys):
    j = Judge({"supported": True, "unsupported_claims": [], "overreach": False,
               "citations_ok": True, "abstained": False, "false_premise_corrected": None,
               "helpful": 4, "note": ""})
    monkeypatch.setattr("ai.generation.llm.get_llm", lambda *a, **k: j)
    assert answer_eval.main(["--limit", "2", "--yes"]) == 0
    out = capsys.readouterr().out
    # The judge saw the question, the full cited passage and the answer.
    assert "is emf only present in cells?" in j.seen[0]
    assert PASSAGE in j.seen[0] and "[S1]" in j.seen[0]
    (saved,) = list(world.glob("answers-*.json"))
    report = json.loads(saved.read_text())
    assert report["cases"] == 2 and report["judge_model"]
    assert report["cost_usd"]["claude-sonnet-5-5"] > 0 and "Spent:" in out
    assert answer_eval.compare() == 0
    assert report["answer_model"] in capsys.readouterr().out


def test_a_failure_is_explained(world, monkeypatch, capsys):
    j = Judge({"supported": False, "unsupported_claims": ["emf is only in cells"],
               "overreach": True, "citations_ok": True, "abstained": False,
               "false_premise_corrected": None, "helpful": 2,
               "note": "Claims a limit the passage does not state."})
    monkeypatch.setattr("ai.generation.llm.get_llm", lambda *a, **k: j)
    answer_eval.main(["--limit", "1", "--yes"])
    out = capsys.readouterr().out
    assert "claims not in the passages: Claims a limit" in out
    assert "not in the passages: emf is only in cells" in out


def test_nothing_runs_without_a_yes(world, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    monkeypatch.setattr("ai.generation.llm.get_llm",
                        lambda *a, **k: pytest.fail("a model was called"))
    assert answer_eval.main(["--limit", "3"]) == 0
    assert "Nothing spent." in capsys.readouterr().out
    assert not list(world.glob("answers-*.json"))


def test_the_question_check(world, monkeypatch, capsys):
    j = Judge({"key_correct": False, "one_answer": True, "self_contained": True,
               "clear": True, "note": "The marked option is wrong."})
    monkeypatch.setattr("ai.generation.llm.get_llm", lambda *a, **k: j)
    if question_eval.main(["--limit", "2", "--yes", "--seed", "1"]) != 0:
        pytest.skip("no approved questions in this database")
    out = capsys.readouterr().out
    if "No approved questions" in out:
        pytest.skip("no approved questions in this database")
    assert "look doubtful" in out and "key correct" in out
    report = json.loads(next(world.glob("questions-*.json")).read_text())
    assert report["checked"] == 2 and report["by_problem"]["key_correct"] == 2
    assert "(marked correct)" in j.seen[0]
