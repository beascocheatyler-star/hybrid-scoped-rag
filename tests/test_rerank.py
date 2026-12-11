"""Local cross-encoder reranker (RERANKER=onnx): ordering, determinism,
offline, and the one-way gate rescue. Real-model tests run when
HSR_TEST_RERANKER_DIR (or models/reranker) holds the ONNX model."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

from app.config import Settings
from app.core import query as Q
from app.core.engine import ChatEngine
from app.core.guard import ScopeDecision
from app.core.local_llm import LocalLLM
from app.core.persona import PRESETS
from app.core.rerank import load_reranker, reranker_dir, reset_reranker

P = PRESETS["generic"]
MODEL = Path(os.getenv("HSR_TEST_RERANKER_DIR", "") or reranker_dir())
try:  # the model is useless without the runtime (e.g. py3.9 venvs without onnxruntime)
    import onnxruntime  # noqa: F401
    import tokenizers  # noqa: F401
    HAVE_RT = True
except ImportError:
    HAVE_RT = False
HAVE = HAVE_RT and (MODEL / "tokenizer.json").is_file()
needs_model = pytest.mark.skipif(not HAVE, reason="no ONNX reranker installed")


class FakeReranker:
    """Scores passages by a keyword, like a cross-encoder would."""

    def __init__(self, keyword, score=3.0):
        self.keyword, self.score, self.calls = keyword, score, 0

    def scores(self, query, passages):
        self.calls += 1
        return [self.score if self.keyword in p else -8.0 for p in passages]

    def rerank(self, query, hits):
        sc = self.scores(query, [h.chunk.text for h in hits])
        return [h for _, h in sorted(zip(sc, hits), key=lambda x: -x[0])]


def eng(store, rr, monkeypatch, floor=0.0):
    s = Settings()
    s.reranker, s.rerank_rescue_floor = "onnx", floor
    monkeypatch.setattr(Q, "get_reranker", lambda settings: rr)
    import app.core.engine as E
    monkeypatch.setattr(E, "get_reranker", lambda settings: rr)
    e = ChatEngine(s, store)
    e._client = LocalLLM()
    return e


def test_missing_model_means_no_reranker(tmp_path):
    reset_reranker()
    assert load_reranker(tmp_path) is None
    s = Settings()
    s.reranker = "off"
    assert Q.get_reranker(s) is None


def test_reranker_reorders_context_after_the_gate(syllabus_store, monkeypatch):
    rr = FakeReranker("Tutoring Center")
    e = eng(syllabus_store, rr, monkeypatch)
    plan = e.plan("Where can I get help with my code?", [], None)
    before = plan.result.decision
    hits = Q.select_context(plan, syllabus_store, e.settings, None)
    assert "Tutoring Center" in hits[0].chunk.text
    assert plan.result.decision == before            # the gate's decision is untouched


def test_rescue_is_one_way(syllabus_store, monkeypatch):
    # In scope already: the reranker is not consulted for the gate.
    rr = FakeReranker("Final exam", score=-9.0)
    e = eng(syllabus_store, rr, monkeypatch)
    plan = e.plan("When is the final exam?", [], None)
    assert plan.result.decision == ScopeDecision.IN_SCOPE and rr.calls == 0
    assert not plan.result.rescued_by_rerank


def test_refused_question_is_rescued_only_above_the_floor(syllabus_store, monkeypatch):
    q = "¿Dónde está la oficina del profesor?"
    e = eng(syllabus_store, FakeReranker("Room 311", score=-1.0), monkeypatch)
    assert e.plan(q, [], None).result.decision == ScopeDecision.OUT_OF_SCOPE
    e = eng(syllabus_store, FakeReranker("Room 311", score=2.0), monkeypatch)
    r = e.plan(q, [], None).result
    assert r.decision == ScopeDecision.BORDERLINE and r.rescued_by_rerank
    assert "Room 311" in r.hits[0].chunk.text
    e = eng(syllabus_store, FakeReranker("Room 311", score=2.0), monkeypatch, floor=99)
    assert e.plan(q, [], None).result.decision == ScopeDecision.OUT_OF_SCOPE


def test_broken_reranker_never_fails_an_answer(syllabus_store, monkeypatch):
    class Broken:
        def scores(self, q, p):
            raise RuntimeError("onnx exploded")

        def rerank(self, q, h):
            raise RuntimeError("onnx exploded")

    e = eng(syllabus_store, Broken(), monkeypatch)
    ans = e.answer("When is the final exam?", P)
    assert "May 11" in ans.text
    assert not e.answer("¿Dónde está la oficina del profesor?", P).in_scope


@needs_model
def test_real_reranker_is_deterministic_offline_and_ranks_the_answer_first(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    reset_reranker()
    rr = load_reranker(MODEL)
    assert rr is not None
    passages = ["Lecture attendance is not graded but is strongly correlated with passing.",
                "The CS Tutoring Center — Comal 140, Monday–Thursday 9 AM–6 PM, free and walk-in.",
                "Late assignments lose 10 percentage points per calendar day."]
    for q in ("Where can I get free tutoring?", "¿Dónde puedo conseguir tutoría gratis?"):
        a = rr.scores(q, passages)
        b = rr.scores(q, list(passages))
        assert a == b
        assert max(range(3), key=lambda i: a[i]) == 1
    assert rr.scores("What is the capital of Japan?", passages)[1] < 0
    reset_reranker()
