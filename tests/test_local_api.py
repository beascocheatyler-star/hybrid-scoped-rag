"""Chat, streaming and status through the HTTP API with the built-in local
engine (no key, LLM_PROVIDER unset -> auto -> local)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.llm import set_llm_override
from tests.test_m4_chat import new_chat, sse_events

EX = Path(__file__).resolve().parent.parent / "examples"
SYL = (EX / "course_ta" / "cs1428_syllabus.md").read_bytes()
RET = (EX / "customer_care" / "returns_and_shipping.md").read_bytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SOURCE_GUIDES", "true")
    for k in ("ANTHROPIC_API_KEY", "OPENAI_BASE_URL", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    import app.config as config
    import app.core.embedding as embedding

    config.reset_settings()
    embedding.reset_embedder()
    set_llm_override(None)
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        c.main = main  # type: ignore[attr-defined]
        c.nb = c.post("/api/v2/notebooks", json={"title": "CS"}).json()["id"]  # type: ignore[attr-defined]
        for name, data in (("cs1428_syllabus.md", SYL), ("returns_and_shipping.md", RET)):
            c.post("/api/v2/notebooks/{}/sources?wait=true".format(c.nb),
                   files={"files": (name, data, "text/markdown")})
        main.jobs.drain()
        yield c
    main.services.close()
    config.reset_settings()


def post(c, chat, content, **kw):
    r = c.post("/api/v2/chats/{}/messages".format(chat), json=dict(content=content, **kw))
    assert r.status_code == 200, r.text
    return r.json()["message"]


def test_status_reports_the_local_engine(client):
    s = client.get("/api/status").json()
    assert s["llm_provider"] == "local" and s["llm_configured"] is True
    assert s["model"] == "local-extractive-v1" and "no network" in s["answer_engine"]
    assert s["retrieval"]["embedding_backend"].startswith("hashing")


def test_v2_chat_answers_with_verified_citations(client):
    m = post(client, new_chat(client), "What is the late work penalty?")
    assert m["decision"] == "in_scope" and m["model"] == "local-extractive-v1"
    assert "10 percentage points per calendar day" in m["content"]
    assert m["citations"] and all(not c["weak"] for c in m["citations"])
    assert m["citations"][0]["source_title"] == "cs1428_syllabus.md"
    assert m["retrieval"]["citation_mode"] == "markers"


def test_small_talk_and_meta_answer_instead_of_503(client):
    chat = new_chat(client)
    hi = post(client, chat, "hello")
    assert hi["decision"] == "small_talk" and "2 sources" in hi["content"] and not hi["citations"]
    meta = post(client, chat, "What can you do?")
    assert meta["decision"] == "meta" and "no AI service" in meta["content"]


def test_off_topic_is_still_refused_by_the_gate(client):
    m = post(client, new_chat(client), "Who won the Super Bowl in 1998?")
    assert m["decision"] == "out_of_scope" and not m["citations"]


def test_unanswerable_in_scope_question_is_declined_not_invented(client):
    m = post(client, new_chat(client), "What is the instructor's favourite colour for the syllabus cover?")
    assert m["decision"] in ("out_of_scope",)
    assert "[1]" not in m["content"]


def test_stream_emits_tokens_and_citations_in_the_existing_format(client):
    chat = new_chat(client)
    r = client.post("/api/v2/chats/{}/messages/stream".format(chat),
                    json={"content": "How long do I have to return an item?"})
    assert r.status_code == 200
    ev = sse_events(r.text)
    names = [e for e, _ in ev]
    assert names[:3] == ["user_message", "decision", "retrieval"]
    assert "token" in names and names[-2:] == ["citations", "done"] and "error" not in names
    text = "".join(d["text"] for e, d in ev if e == "token")
    done = ev[-1][1]["message"]
    assert text == done["content"] and "45 days" in text
    cits = dict(ev)["citations"]
    assert cits["mode"] == "markers" and cits["citations"][0]["source_title"] == "returns_and_shipping.md"


def test_stream_small_talk(client):
    r = client.post("/api/v2/chats/{}/messages/stream".format(new_chat(client)), json={"content": "thanks"})
    ev = sse_events(r.text)
    assert [e for e, _ in ev][-1] == "done" and "error" not in [e for e, _ in ev]
    assert ev[-1][1]["message"]["content"].startswith("You're welcome")


def test_followup_uses_the_condensed_query(client):
    chat = new_chat(client)
    post(client, chat, "When is Exam 1?")
    m = post(client, chat, "What chapters does it cover?")
    assert m["decision"] in ("in_scope", "borderline")
    assert "chapters 1–5" in m["content"]


def test_v1_chat_and_legacy_search(client):
    client.post("/api/documents", files={"files": ("returns_and_shipping.md", RET, "text/markdown")})
    r = client.post("/api/chat", json={"message": "How much is overnight shipping?"})
    assert r.status_code == 200 and "$29.95" in r.json()["answer"]


def test_studio_and_guides_stay_extractive(client):
    srcs = client.get("/api/v2/notebooks/{}/sources".format(client.nb)).json()
    srcs = srcs if isinstance(srcs, list) else srcs["sources"]
    assert all(s["guide"].get("generated_by") == "extractive" for s in srcs)
    r = client.post("/api/v2/notebooks/{}/artifacts".format(client.nb), json={"type": "flashcards"})
    assert r.status_code == 202
    client.main.jobs.drain()
    arts = client.get("/api/v2/notebooks/{}/artifacts".format(client.nb)).json()
    arts = arts if isinstance(arts, list) else arts["artifacts"]
    assert arts[0]["status"] == "ready" and arts[0]["generated_by"] == "extractive"
