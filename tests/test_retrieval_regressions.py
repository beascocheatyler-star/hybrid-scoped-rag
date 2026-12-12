"""Regression cases for retrieval, anchoring, and scoped answers."""

import pytest

from app.core import retrieval as R
from app.core.chunking import chunk_spans
from app.core.embedding import HashingEmbedder
from app.core.guard import ScopeDecision, classify
from app.core.local_llm import LocalLLM
from app.core.metadata import ScopeFilter
from tests.test_invariants import PERSONA, _engine, two_doc_store


def index(**kw):
    idx = R.HybridIndex(HashingEmbedder(64), semantic_weight=0, **kw)
    idx.add_chunks([
        R.Chunk("a", "a", "a.md", 0, "exam schedule", {"term": "spring"}, embedding=[1., 0.]),
        R.Chunk("b", "b", "b.md", 0, "exam date", {"term": "spring"}, embedding=[0., 1.])
    ])
    idx.embedder.embed_query = lambda text: [0., 1.]
    return idx


def test_filters_are_intersected():
    idx = index()
    scope = ScopeFilter.parse({"term": "spring"}, doc_ids=["a"])
    assert idx.search("exam", scope=scope, doc_ids=[]) == []
    assert idx.search("exam", scope=scope, doc_ids=["b"]) == []
    assert [h.chunk.doc_id for h in idx.search("exam", scope=scope, doc_ids=["a"])] == ["a"]
    assert scope.doc_ids == {"a"}


def test_engine_intersects_filters(tmp_path, two_doc_store):
    engine, client = _engine(tmp_path, two_doc_store)
    result = engine.answer("final exam", PERSONA, scope=ScopeFilter.parse({"course": "cs1428"}), doc_ids=[])
    assert result.decision == ScopeDecision.EMPTY_SCOPE
    assert client.call_count == 0


@pytest.mark.parametrize("limit", [1, 10000])
def test_no_repeat_bonus(monkeypatch, limit):
    monkeypatch.setattr(R, "_NUMPY_MIN", limit)
    idx = index()
    single = idx.search("exam")[0]
    repeated = idx.search("exam " * 8)[0]
    assert 0 < repeated.normalized <= 1
    assert single.normalized == repeated.normalized


def test_disabled_lexical_cannot_add_or_replace_a_dense_hit():
    idx = index(lexical_weight=0)
    hits = idx.search("schedule", top_k=1)
    assert [h.chunk.chunk_id for h in hits] == ["b"]
    assert hits[0].lexical_rank is None
    assert index(lexical_weight=0, dense_weight=0).search("exam") == []


def test_nonpositive_limits():
    idx = index()
    assert not idx.search("exam", top_k=-1)
    assert not idx.search("exam", candidate_k=-1)


def test_no_rescue_when_disabled():
    hit = R.SearchHit(index()._chunks[0], .01, 0., dense_score=1., expanded_relevance=1.)
    assert not classify("exam", [hit], .42, False, dense_rescue_floor=1.,
                        expansion_rescue_floor=1.).allows_llm


def test_repeated_text_maps_to_the_right_occurrence():
    for overlap in (0, 2):
        spans = chunk_spans("abcd" * 8, chunk_size=8, overlap=overlap)
        assert [s.end for s in spans] == [8, 16, 24, 32]
        assert spans[-1].start == 24 - overlap


def test_scoped_names_in_prompts_and_local_replies(tmp_path, two_doc_store):
    engine, fake = _engine(tmp_path, two_doc_store)
    scope = ScopeFilter.parse({"course": "cs1428"})
    engine.answer("When is the final exam?", PERSONA, scope=scope)
    assert "returns.md" not in fake.last["system"]
    engine._client = LocalLLM()
    for q in ["hello", "what sources do you have?", "quantum chromodynamics"]:
        ans = engine.answer(q, PERSONA, scope=scope)
        assert "returns.md" not in ans.text
        assert "syllabus.md" in ans.text


def test_stream_refusal_only_plans_once(tmp_path, two_doc_store, monkeypatch):
    engine, _ = _engine(tmp_path, two_doc_store)
    plans = []
    original = engine.plan

    def plan(*args):
        plans.append(args)
        return original(*args)

    monkeypatch.setattr(engine, "plan", plan)
    scope = ScopeFilter.parse({"course": "cs1428"})
    events = dict(engine.answer_stream("quantum chromodynamics", PERSONA, scope=scope))
    assert len(plans) == 1
    assert events["done"]["answer_obj"].text == events["decision"]["refusal"]
    assert "returns.md" not in events["decision"]["refusal"]


def test_incomplete_embedding_batch_is_atomic(monkeypatch):
    idx = index()
    monkeypatch.setattr(idx.embedder, "embed_batch", lambda texts: [])
    with pytest.raises(ValueError, match="one vector per chunk"):
        idx.add_chunks([R.Chunk("c", "c", "c.md", 0, "cosmos")])
    assert len(idx) == 2
    assert not idx.term_present("cosmos")


def test_empty_non_object_is_not_a_filter():
    with pytest.raises(ValueError, match="object"):
        ScopeFilter.parse([])


def test_excluded_guides_are_not_suggested(tmp_path, two_doc_store, monkeypatch):
    from types import SimpleNamespace

    engine, _ = _engine(tmp_path, two_doc_store)
    guides = [SimpleNamespace(id=d.doc_id, metadata=d.metadata, guide={"questions": [d.name]})
              for d in two_doc_store.list_documents()]
    monkeypatch.setattr(engine.store, "list_sources", lambda: guides, raising=False)
    assert engine._suggestions(ScopeFilter.parse({"course": "cs1428"})) == ["syllabus.md"]


def test_dense_cutoff_and_lexical_gate_agree_across_backends(monkeypatch):
    idx = index(lexical_weight=0)
    idx.add_chunks([R.Chunk(str(i), "d", "x", i, "exam", embedding=[0., 1.]) for i in range(50)])
    monkeypatch.setattr(R, "_NUMPY_MIN", 1)
    hits = idx.search("exam", top_k=2, candidate_k=2)
    assert [h.chunk.chunk_id for h in hits] == ["b", "0"]
    assert hits[0].normalized > 0


def test_expansion_cannot_displace_the_gate_anchor_below_depth():
    idx = R.HybridIndex(HashingEmbedder(64), semantic_weight=0, dense_weight=0)
    idx.add_chunks([R.Chunk("a", "a", "a.md", 0, "zebra other"),
                    R.Chunk("b", "b", "b.md", 0, "instructor " * 8)])
    hits = idx.search("zebra professor", top_k=1, candidate_k=1)
    assert hits[0].chunk.chunk_id == "a"
    assert hits[0].lexical_rank == 2
    assert hits[0].normalized > 0
