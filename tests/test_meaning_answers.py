"""How the meaning models reach the answer and the gate: the neural meaning
path in the local engine (only with a neural embedder, only for a clear
winner), the top-n dense rescue, and the built-in model's sentence score."""

from __future__ import annotations

import math

from app.core import local_llm as L
from app.core.embedding import HashingEmbedder
from app.core.guard import ScopeDecision, classify
from app.core.retrieval import Chunk, SearchHit

PASSAGE = ("Refunds go back to the original payment method within 5 business days "
           "of the return being received. Store credit is issued instantly. "
           "Gift cards never expire.")
QUESTION = "How fast do I get my money back?"


class FakeNeural:
    """A stand-in for a sentence-embedding model: 3-d vectors by keyword."""

    name = "onnx:fake"
    dimensions = 3

    def __init__(self, axis_of):
        self.axis_of = axis_of

    def _vec(self, text):
        v = [0.05, 0.05, 0.05]
        for key, vec in self.axis_of.items():
            if key in text.lower():
                v = list(vec)
                break
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    def embed(self, text):
        return self._vec(text)

    def embed_query(self, text):
        return self._vec(text)

    def embed_batch(self, texts):
        return [self._vec(t) for t in texts]


def _answer(embedder, unsure=True):
    return L.answer_from_passages(QUESTION, [L.Passage(1, PASSAGE, "policy.md")],
                                  embedder, unsure=unsure)


def test_hashing_embedder_never_uses_the_meaning_path():
    r = _answer(HashingEmbedder(256))
    assert r.declined


def test_neural_clear_winner_is_answered_with_a_meaning_note():
    emb = FakeNeural({"money back": (1, 0, 0), "refunds go back": (0.95, 0.31, 0),
                      "store credit": (0.3, 0.95, 0), "gift cards": (0, 0, 1)})
    r = _answer(emb)
    assert not r.declined
    assert "Refunds go back to the original payment method" in r.text
    assert "[1]" in r.text and "by meaning" in r.text


def test_neural_without_a_clear_margin_still_declines():
    emb = FakeNeural({"money back": (1, 0, 0), "refunds go back": (0.9, 0.44, 0),
                      "store credit": (0.88, 0.47, 0), "gift cards": (0, 0, 1)})
    assert _answer(emb).declined


def test_neural_low_similarity_declines():
    emb = FakeNeural({"money back": (1, 0, 0), "refunds go back": (0.5, 0.87, 0),
                      "store credit": (0, 1, 0), "gift cards": (0, 0, 1)})
    assert _answer(emb).declined


class FakeMeaning:
    def __init__(self):
        self.calls = 0

    def neighbours(self, term, n=5, min_sim=0.55):
        return []

    def embed_text(self, text, expand=False):
        self.calls += 1
        return None


def test_builtin_meaning_model_is_consulted_and_optional():
    m = FakeMeaning()
    r = L.answer_from_passages("When do gift cards expire?", [L.Passage(1, PASSAGE, "p.md")],
                               HashingEmbedder(256), meaning=m)
    assert not r.declined and m.calls >= 1
    r2 = L.answer_from_passages("When do gift cards expire?", [L.Passage(1, PASSAGE, "p.md")],
                                HashingEmbedder(256))
    assert r2.text == r.text


def _hit(i, dense):
    c = Chunk(chunk_id=str(i), doc_id="d", doc_name="d.md", position=i, text="x")
    return SearchHit(chunk=c, score=1.0, normalized=0.0, coverage=0.0, dense_score=dense)


def test_dense_rescue_top_n_needs_agreement():
    hits = [_hit(0, 0.50), _hit(1, 0.10)]
    one = classify("is this covered by the policy", hits, relevance_floor=0.42,
                   corpus_empty=False, dense_rescue_floor=0.40)
    two = classify("is this covered by the policy", hits, relevance_floor=0.42,
                   corpus_empty=False, dense_rescue_floor=0.40, dense_rescue_top_n=2)
    assert one.decision == ScopeDecision.BORDERLINE and one.rescued_by_dense
    assert two.decision == ScopeDecision.OUT_OF_SCOPE
    agree = classify("is this covered by the policy", [_hit(0, 0.5), _hit(1, 0.45)],
                     relevance_floor=0.42, corpus_empty=False, dense_rescue_floor=0.40,
                     dense_rescue_top_n=2)
    assert agree.decision == ScopeDecision.BORDERLINE


def test_a_stem_match_inside_a_name_is_not_evidence():
    """"won't build" must not be answered with "Comal Building"."""
    passages = [L.Passage(1, "Office hours and location. Office: Comal Building, Room 311.", "syl.md"),
                L.Passage(2, "Grading of programs. A program that does not compile receives "
                             "at most 40% of the points.", "syl.md")]
    r = L.answer_from_passages("What if my code won't build?", passages, HashingEmbedder(256))
    assert "Comal Building" not in r.text
    assert L.name_tokens("Office: Comal Building, Room 311.") >= {"comal", "building"}
    # The same word in the question's own form still counts in full.
    r2 = L.answer_from_passages("Where is the Comal Building?", passages[:1], HashingEmbedder(256))
    assert not r2.declined and "Comal Building" in r2.text
