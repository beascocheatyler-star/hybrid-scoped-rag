"""Check the native bridge against the reference implementation on the same data."""
import random
from pathlib import Path

import pytest

from app.core.embedding import HashingEmbedder
from app.core.lexicon import IRREGULAR, NO_EXPANSION, SYNONYMS
from app.core.metadata import ScopeFilter
from app.core.retrieval import STOPWORDS, Chunk, HybridIndex


def test_rust_lexicon_is_current():
    root = Path(__file__).resolve().parents[1] / "rust" / "lexicon"

    def read(name):
        return (root / (name + ".txt")).read_text(encoding="utf-8").splitlines()

    assert read("stopwords") == sorted(STOPWORDS)
    assert read("irregular") == [f"{w} {s}" for w, s in sorted(IRREGULAR.items())]
    assert read("synonyms") == [
        " ".join([w] + sorted(s - NO_EXPANSION)) for w, s in sorted(SYNONYMS.items())
    ]


@pytest.mark.parametrize("lexical,dense", [(1., 1.), (0., 1.), (1., 0.), (0., 0.)])
def test_differential(monkeypatch, lexical, dense):
    pytest.importorskip("hsr_native")
    rng = random.Random(83)
    indexes = []
    for name in ("python", "rust"):
        monkeypatch.setenv("HSR_RANKER", name)
        indexes.append(HybridIndex(HashingEmbedder(128), lexical_weight=lexical,
                                   dense_weight=dense, semantic_weight=0))
    words = ["finance", "financial", "bikes", "instructor", "fees", "exam", "midterm", "猫"]
    texts = [" ".join(rng.choices(words, k=9)) for _ in range(68)]
    for i, text in enumerate(texts):
        for idx in indexes:
            idx.add_chunks([Chunk(str(i), str(i % 4), "file", i, text, {"g": str(i % 3)})])
    for query in ["exam exam professor", "vehicles", "猫", "fees bike", "tests", "the"]:
        for scope in [None, ScopeFilter.parse({"g": "1"}), ScopeFilter.parse(doc_ids=[])]:
            for depth in (2, 14):
                a, b = [i.search(query, scope=scope, candidate_k=depth) for i in indexes]
                assert [h.chunk.chunk_id for h in a] == [h.chunk.chunk_id for h in b]
                for x, y in zip(a, b):
                    assert (x.lexical_rank, x.dense_rank) == (y.lexical_rank, y.dense_rank)
                    for key in ("score", "normalized", "coverage", "dense_score", "expanded_relevance"):
                        assert getattr(x, key) == pytest.approx(getattr(y, key), abs=1e-12)
    for idx in indexes:
        idx.remove_document("1")
        idx.add_chunks([Chunk("new", "5", "z", 0, "zebra")])
        idx.update_metadata("5", {"g": "z"})
        if lexical or dense:
            assert idx.search("zebra", scope=ScopeFilter.parse({"g": "z"}))[0].chunk.chunk_id == "new"
        idx.clear()
        assert not idx.search("zebra")
