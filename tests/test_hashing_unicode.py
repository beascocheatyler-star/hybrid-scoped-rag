"""HashingEmbedder v2: Unicode words for non-ASCII text, ASCII unchanged."""

from __future__ import annotations

import json
import re

from app.core.embedding import HashingEmbedder, _words, vector_signature
from app.core.store import DocumentStore

_V1_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'_-]*")


def test_ascii_words_are_identical_to_v1():
    text = "Late work loses 10% per day; office hours are Tuesdays at 2pm."
    assert _words(text) == _V1_WORD_RE.findall(text.lower())


def test_non_ascii_words_stay_whole():
    assert _words("¿Cuándo es el examen final?") == ["cuándo", "es", "el", "examen", "final"]
    assert _words("Wann ist die Prüfung?")[-1] == "prüfung"
    assert _words("Когда экзамен?") == ["когда", "экзамен"]


def test_non_latin_text_now_produces_a_vector():
    vec = HashingEmbedder(dimensions=64).embed("期末試験はいつですか")
    assert any(vec)


def test_signature_carries_the_vector_version():
    assert vector_signature(HashingEmbedder(dimensions=64)) == "hashing:64:v2"


def test_v1_cache_is_reembedded(tmp_path):
    store = DocumentStore(data_dir=tmp_path, embedder=HashingEmbedder(dimensions=64))
    store.add("a.md", "Prüfung am Montag.".encode("utf-8"))
    path = tmp_path / "corpus.json"
    raw = json.loads(path.read_text("utf-8"))
    raw["embedding_signature"] = "hashing:64"  # what a v1 build wrote
    path.write_text(json.dumps(raw), "utf-8")

    reloaded = DocumentStore(data_dir=tmp_path, embedder=HashingEmbedder(dimensions=64))
    assert json.loads(path.read_text("utf-8"))["embedding_signature"] == "hashing:64:v2"
    assert reloaded.index.search("Prüfung", top_k=3)
