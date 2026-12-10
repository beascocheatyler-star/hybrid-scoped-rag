"""The built-in meaning model (app/core/semantic.py), query expansion, and the
optional neural (ONNX) meaning model: deterministic, incremental, graceful on
small corpora and without NumPy, persisted with a version, and never touching
the network."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

from app.core import semantic as S
from app.core.embedding import HashingEmbedder, build_embedder
from app.core.retrieval import Chunk, HybridIndex

np = pytest.importorskip("numpy")

EX = Path(__file__).resolve().parent.parent / "examples"
EMB = HashingEmbedder(256)


def _chunks(path: Path, size: int = 700, prefix: str = "c"):
    text = path.read_text("utf-8")
    parts = [text[i:i + size] for i in range(0, len(text), size)]
    return [Chunk(chunk_id="{}{}".format(prefix, i), doc_id=prefix, doc_name=path.name,
                  position=i, text=p) for i, p in enumerate(parts)]


def _index(chunks, **kw):
    ix = HybridIndex(embedder=EMB, **kw)
    ix.add_chunks(chunks)
    return ix


FARADAY = EX / "public_domain" / "faraday_candle_lecture1.md"
DARWIN = EX / "public_domain" / "darwin_origin_ch3.md"


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_training_is_deterministic():
    a = _index(_chunks(FARADAY)).semantic_model()
    b = _index(_chunks(FARADAY)).semantic_model()
    assert a is not None and b is not None
    assert a.terms == b.terms
    assert np.array_equal(a.proj, b.proj)
    assert a.neighbours("candl", n=5, min_sim=0.0) == b.neighbours("candl", n=5, min_sim=0.0)
    q = "How does the melted wax reach the flame?"
    ra = [h.chunk.chunk_id for h in _index(_chunks(FARADAY)).search(q)]
    rb = [h.chunk.chunk_id for h in _index(_chunks(FARADAY)).search(q)]
    assert ra == rb


def test_meaning_is_a_third_ranked_list():
    ix = _index(_chunks(FARADAY))
    hits = ix.search("Why does the candle not burn down the side?")
    assert any(h.semantic_rank is not None and h.semantic_score > 0 for h in hits)
    assert any("meaning" in h.retrievers for h in hits)
    off = _index(_chunks(FARADAY), semantic_weight=0.0)
    assert off.semantic_model() is None
    assert all(h.semantic_rank is None for h in off.search("candle flame"))


def test_off_topic_vocabulary_gets_no_meaning_vector():
    model = _index(_chunks(FARADAY)).semantic_model()
    assert model.embed_text("kubernetes cluster autoscaling") is None
    assert model.known("kubernetes cluster autoscaling") == 0.0


def test_small_corpus_falls_back_to_hashing_only():
    tiny = [Chunk(chunk_id="t0", doc_id="t", doc_name="t.md", position=0,
                  text="Office hours are on Tuesday. Bring your laptop.")]
    ix = _index(tiny)
    assert ix.semantic_model() is None
    hits = ix.search("When are office hours?")
    assert hits and hits[0].semantic_rank is None and hits[0].lexical_rank == 1


def test_without_numpy_everything_still_works(monkeypatch):
    monkeypatch.setattr(S, "_np", None)
    assert not S.available()
    ix = _index(_chunks(FARADAY))
    assert ix.semantic_model() is None
    assert ix.search("candle flame")


def test_incremental_fold_in_then_retrain_on_growth():
    base = _chunks(FARADAY)
    ix = _index(base)
    m1 = ix.semantic_model()
    n1 = m1.n_trained
    # A small addition is folded into the current model without retraining.
    extra = _chunks(DARWIN, prefix="d")
    ix.add_chunks(extra[:1])
    assert ix.semantic_model() is m1
    assert ix.semantic_vector(extra[0]) is not None or m1.embed_text(extra[0].text) is None
    # Growth beyond RETRAIN_GROWTH retrains (on the next use).
    ix.add_chunks(extra[1:])
    m2 = ix.semantic_model()
    assert m2 is not m1 and m2.n_trained > n1
    assert "seedl" in m2.vocab or "seedling" in m2.vocab
    # Removing a document retrains too.
    ix.remove_document("d")
    m3 = ix.semantic_model()
    assert m3 is not m2 and np.array_equal(m3.proj, m1.proj)


def test_cache_round_trip_and_version_bump(tmp_path, monkeypatch):
    cache = tmp_path / "semantic.npz"
    ix = _index(_chunks(FARADAY))
    ix.semantic_cache = cache
    m = ix.semantic_model()
    assert cache.is_file()
    fp = S.fingerprint([c.chunk_id for c in _chunks(FARADAY)])
    loaded = S.SemanticModel.load(cache, fp)
    assert loaded is not None and np.array_equal(loaded.proj, m.proj)
    assert S.SemanticModel.load(cache, "other-fingerprint") is None
    # A new SEMANTIC_VERSION invalidates both the fingerprint and the file.
    monkeypatch.setattr(S, "SEMANTIC_VERSION", S.SEMANTIC_VERSION + 1)
    assert S.SemanticModel.load(cache, fp) is None
    assert S.fingerprint([c.chunk_id for c in _chunks(FARADAY)]) != fp


def test_corrupt_cache_is_ignored_and_retrained(tmp_path):
    cache = tmp_path / "semantic.npz"
    cache.write_bytes(b"not a model")
    ix = _index(_chunks(FARADAY))
    ix.semantic_cache = cache
    assert ix.semantic_model() is not None


def test_notebook_persists_the_model_next_to_its_sources(settings):
    from app.core.embedding import get_embedder
    from app.core.services import build_services
    svc = build_services(settings, get_embedder("hashing", 256), recover_jobs=False)
    try:
        nb = svc.registry.default_store()
        nb.add(FARADAY.name, FARADAY.read_bytes())
        assert nb.index.semantic_model() is not None
        assert (nb.notebook_dir / "semantic.npz").is_file()
    finally:
        svc.close()


def test_runtime_needs_no_network(no_network, tmp_path):
    ix = _index(_chunks(FARADAY))
    ix.semantic_cache = tmp_path / "m.npz"
    assert ix.semantic_model() is not None
    assert ix.search("Why is a cup formed at the top of the candle?")


# --- query expansion -------------------------------------------------------

def test_expansion_swaps_only_absent_words_for_corpus_forms():
    ix = _index(_chunks(EX / "customer_care" / "returns_and_shipping.md"))
    with ix._lock:
        ix._cand_ids = None
        terms, subs = ix.expand_terms(["shoes", "wore", "refund"])
    assert ("shoes", "footwear") in subs
    assert ("wore", "wear") in subs
    assert "refund" in terms and all(a != "refund" for a, _ in subs)
    ix.expand_queries = False
    with ix._lock:
        assert ix.expand_terms(["shoes"]) == (["shoes"], [])


def test_expansion_never_changes_the_gate_evidence():
    ix = _index(_chunks(EX / "customer_care" / "returns_and_shipping.md"))
    on = ix.search("Can I send back shoes I already wore?")
    ix.expand_queries = False
    off = ix.search("Can I send back shoes I already wore?")
    assert max(h.normalized for h in on) == pytest.approx(max(h.normalized for h in off))
    assert on[0].coverage == pytest.approx(off[0].coverage)
    assert max(h.expanded_relevance for h in on) > 0
    assert all(h.expanded_relevance == 0 for h in off)


# --- optional neural model ---------------------------------------------------

def test_missing_neural_model_falls_back_to_hashing(monkeypatch, tmp_path, no_network):
    monkeypatch.setenv("EMBEDDING_MODEL_DIR", str(tmp_path / "nothing-here"))
    emb = build_embedder("onnx", 128)
    assert emb.name == "hashing"


def _model_dir():
    raw = os.environ.get("HSR_TEST_MODEL_DIR") or os.environ.get("EMBEDDING_MODEL_DIR") or ""
    for cand in (raw, str(Path(__file__).resolve().parents[1] / "models" / "meaning")):
        if cand and (Path(cand) / "tokenizer.json").is_file():
            return cand
    return None


@pytest.mark.skipif(_model_dir() is None, reason="no local ONNX meaning model installed")
def test_neural_model_loads_offline_and_is_deterministic(monkeypatch, no_network):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from app.core.embedding import OnnxEmbedder
    emb = OnnxEmbedder(_model_dir())
    assert emb.name.startswith("onnx:") and emb.dimensions > 100
    a = emb.embed_batch(["When is the final exam?", "¿Cuándo es el examen final?", "Recipe for lasagna"])
    b = emb.embed_batch(["When is the final exam?", "¿Cuándo es el examen final?", "Recipe for lasagna"])
    assert np.allclose(a, b)
    v = np.array(a)
    assert v[0] @ v[1] > v[0] @ v[2] + 0.2
