"""An empty selection means "nothing selected", never "everything".

``doc_ids`` / ``source_ids`` semantics on every entry point:

* absent / ``null``  -> no allowlist: every document is in scope;
* ``[]``             -> the user selected nothing: EMPTY_SCOPE, no LLM call;
* ``[id, ...]``      -> only those documents.

Before this fix ``[]`` was treated like ``null``, so unticking every source
in the UI silently searched the whole notebook (fail-open).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.metadata import ScopeFilter

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SYLLABUS = (EXAMPLES / "course_ta" / "cs1428_syllabus.md").read_bytes()
RETURNS = b"# Returns Policy\n\nBoots may be returned within thirty days of delivery for a full refund.\n"


# ------------------------------------------------------------ ScopeFilter

def test_parse_none_is_unrestricted_and_empty_list_matches_nothing():
    everything = ScopeFilter.parse(None, None)
    nothing = ScopeFilter.parse(None, [])
    assert everything.is_empty and everything.matches("any", {})
    assert not nothing.is_empty
    assert nothing.doc_ids == set()
    assert not nothing.matches("any", {})
    assert nothing.describe() == "no documents selected"


def test_empty_list_with_metadata_filter_still_matches_nothing():
    scope = ScopeFilter.parse({"course": "cs1428"}, [])
    assert not scope.matches("d1", {"course": "cs1428"})


# ------------------------------------------------------------ v1 API

class _Msgs:
    def __init__(self):
        self.call_count = 0

    def create(self, **kwargs):  # pragma: no cover - must never be reached here
        self.call_count += 1
        raise AssertionError("LLM must not be called for an empty selection")


class _Stub:
    def __init__(self):
        self.messages = _Msgs()


@pytest.fixture
def v1(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    import app.config as config
    import app.core.embedding as embedding

    config.reset_settings()
    embedding.reset_embedder()
    import app.main as main

    importlib.reload(main)
    stub = _Stub()
    main.engine._client = stub
    with TestClient(main.app) as c:
        c.stub = stub  # type: ignore[attr-defined]
        c.post("/api/documents",
               files={"files": ("cs1428_syllabus.md", SYLLABUS, "text/markdown")})
        c.post("/api/documents",
               files={"files": ("returns.md", RETURNS, "text/markdown")})
        yield c
    main.services.close()
    config.reset_settings()
    embedding.reset_embedder()


def test_v1_chat_with_empty_doc_ids_is_empty_scope_without_llm_call(v1):
    body = v1.post("/api/chat", json={"message": "How is the final grade calculated?",
                                      "doc_ids": []}).json()
    assert body["decision"] == "empty_scope"
    assert body["in_scope"] is False
    assert body["citations"] == []
    assert v1.stub.messages.call_count == 0


def test_v1_search_with_null_doc_ids_still_searches_everything(v1):
    body = v1.post("/api/search", json={"query": "refund boots", "doc_ids": None}).json()
    assert body["documents_in_scope"] == 2
    assert "returns.md" in {h["doc_name"] for h in body["hits"]}


def test_v1_search_with_empty_doc_ids_returns_nothing(v1):
    body = v1.post("/api/search", json={"query": "refund boots", "doc_ids": []}).json()
    assert body["decision"] == "empty_scope"
    assert body["documents_in_scope"] == 0
    assert body["hits"] == []


# ------------------------------------------------------------ v2 API

@pytest.fixture
def v2(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import app.config as config
    import app.core.embedding as embedding

    config.reset_settings()
    embedding.reset_embedder()
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        nb = c.post("/api/v2/notebooks", json={"title": "t"}).json()["id"]
        ids = {}
        for name, data in [("syllabus.md", SYLLABUS), ("returns.md", RETURNS)]:
            r = c.post("/api/v2/notebooks/{}/sources?wait=true".format(nb),
                       files={"files": (name, data, "text/markdown")})
            assert r.status_code == 202, r.text
            ids[name] = r.json()["queued"][0]["source_id"]
        c.nb, c.ids = nb, ids  # type: ignore[attr-defined]
        yield c
    main.services.close()
    config.reset_settings()
    embedding.reset_embedder()


def _search(c, source_ids):
    r = c.post("/api/v2/notebooks/{}/search".format(c.nb),
               json={"query": "refund window boots", "source_ids": source_ids})
    assert r.status_code == 200, r.text
    return r.json()


def test_v2_search_null_means_all_sources(v2):
    body = _search(v2, None)
    assert body["documents_in_scope"] == 2
    assert "returns.md" in {h["doc_name"] for h in body["hits"]}


def test_v2_search_selected_source_excludes_the_rest(v2):
    body = _search(v2, [v2.ids["syllabus.md"]])
    assert all(h["doc_name"] == "syllabus.md" for h in body["hits"])


def test_v2_search_empty_selection_is_empty_scope(v2):
    body = _search(v2, [])
    assert body["decision"] == "empty_scope"
    assert body["documents_in_scope"] == 0
    assert body["hits"] == []
