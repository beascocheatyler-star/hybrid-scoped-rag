"""v2 chats: an empty source selection is EMPTY_SCOPE with no LLM call.

Complements tests/test_empty_selection.py (ScopeFilter, v1, v2 search) for
the persistent chat and SSE paths added in M4.
"""

from __future__ import annotations

from tests.test_m4_chat import client, new_chat, sse_events  # noqa: F401  (fixture)


def test_chat_created_with_empty_selection_refuses_without_llm(client):  # noqa: F811
    cid = new_chat(client, source_ids=[])
    before = client.fake.call_count
    r = client.post("/api/v2/chats/{}/messages".format(cid),
                    json={"content": "What is the late work penalty?"})
    assert r.status_code == 200, r.text
    msg = r.json()["message"]
    assert msg["decision"] == "empty_scope"
    assert msg["citations"] == []
    assert client.fake.call_count == before


def test_message_with_empty_selection_refuses_without_llm(client):  # noqa: F811
    cid = new_chat(client)
    before = client.fake.call_count
    r = client.post("/api/v2/chats/{}/messages".format(cid),
                    json={"content": "What is the late work penalty?", "source_ids": []})
    assert r.json()["message"]["decision"] == "empty_scope"
    assert client.fake.call_count == before
    # The empty selection is persisted on the chat, not silently widened.
    assert client.get("/api/v2/chats/{}".format(cid)).json()["source_ids"] == []


def test_stream_with_empty_selection_is_decision_plus_done(client):  # noqa: F811
    cid = new_chat(client)
    before = client.fake.call_count
    r = client.post("/api/v2/chats/{}/messages/stream".format(cid),
                    json={"content": "What is the late work penalty?", "source_ids": []})
    ev = sse_events(r.text)
    assert [e for e, _ in ev] == ["user_message", "decision", "done"]
    assert ev[1][1]["decision"] == "empty_scope" and ev[1][1]["allowed"] is False
    assert client.fake.call_count == before


def test_null_selection_still_answers(client):  # noqa: F811
    cid = new_chat(client)
    r = client.post("/api/v2/chats/{}/messages".format(cid),
                    json={"content": "What is the late work penalty?", "source_ids": None})
    assert r.json()["message"]["decision"] in ("in_scope", "borderline")
