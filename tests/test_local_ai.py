"""A model on this machine (LLM_PROVIDER=ollama) writing answers: grounding
guard, fallbacks, streaming, loopback-only networking.

A fake Ollama server (stdlib http.server on 127.0.0.1) plays the model, so
these tests need neither Ollama nor a model and run everywhere.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.config import Settings
from app.core.engine import ChatEngine
from app.core.grounding import Grounder, SentenceStream, numbers_ok
from app.core.guard import ScopeDecision
from app.core.llm import OllamaLLM, get_llm, ollama_base_url, provider_name
from app.core.local_llm import LOCAL_MODEL_NAME, LocalLLM
from app.core.persona import PRESETS

P = PRESETS["generic"]


class FakeOllama:
    """``reply`` is a str (the model's whole answer) or a callable(messages)."""

    def __init__(self):
        self.reply = "Nothing."
        self.delay = 0.0
        self.status = 200
        self.calls = []
        self.models = ["qwen2.5:7b-instruct"]
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"models": [{"name": m, "model": m} for m in fake.models]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.calls.append(req)
                if fake.status != 200:
                    self.send_response(fake.status)
                    self.end_headers()
                    self.wfile.write(b'{"error":"boom"}')
                    return
                text = fake.reply(req["messages"]) if callable(fake.reply) else fake.reply
                time.sleep(fake.delay)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                if not req.get("stream"):
                    self.wfile.write(json.dumps({"message": {"content": text}, "done": True,
                                                 "prompt_eval_count": 10, "eval_count": 5}).encode())
                    return
                for i in range(0, len(text), 9):
                    self.wfile.write((json.dumps({"message": {"content": text[i:i + 9]},
                                                  "done": False}) + "\n").encode())
                    self.wfile.flush()
                self.wfile.write((json.dumps({"message": {"content": ""}, "done": True,
                                              "prompt_eval_count": 10, "eval_count": 5}) + "\n").encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def llm(self, timeout=10.0):
        return OllamaLLM(host="127.0.0.1:{}".format(self.port), timeout=timeout)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    f = FakeOllama()
    yield f
    f.close()


def engine(store, llm):
    e = ChatEngine(Settings(), store)
    e._client = llm
    return e


def closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# --- the grounding guard ----------------------------------------------------

PASS = ["Final exam: Monday, May 11, 8:00–10:30 AM, in the regular classroom. Cumulative.",
        "Each student has three late days for the semester that may be used to waive the penalty.",
        "Orders can be modified or cancelled within 60 minutes of being placed."]


def test_numbers_must_come_from_the_cited_passage():
    assert numbers_ok("The final is on May 11 at 8:00 [1].", [PASS[0]])
    assert not numbers_ok("The final is on May 12 [1].", [PASS[0]])
    assert numbers_ok("You get 3 late days.", [PASS[1]])        # "three" in the source
    assert not numbers_ok("You get 4 late days.", [PASS[1]])


def test_guard_keeps_supported_drops_invented_and_recites():
    g = Grounder(PASS)
    assert g.check("The final exam is on Monday, May 11, from 8:00 to 10:30 AM [1].").keep
    v = g.check("The final exam is on Monday, May 12 [1].")
    assert not v.keep and "number" in v.reason
    v = g.check("Orders can be cancelled within 60 minutes of being placed [1].")
    assert v.keep and v.reason.startswith("re-cited") and v.text.endswith("[3].")
    assert not g.check("The moon orbits Mars and is made of cheese.").keep      # uncited claim
    assert g.check("Here is what I found:").keep                                # connective
    assert not g.check("Final exam: Monday, May 11 [9].").cited                 # no such passage


def test_report_with_no_claim_keeps_nothing():
    rep = Grounder(PASS).run("Sure! Let me help. I hope this helps.")
    assert rep.cited_count == 0 and rep.text() == ""


def test_sentence_stream_equals_batch_and_never_shows_dropped_text():
    text = ("Here is what I found: The final exam is on Monday, May 11 [1]. It is on May 14 [1]. "
            "Orders can be cancelled within 60 minutes of being placed [3]. Let me know!")
    batch = Grounder(PASS).run(text)
    for step in (1, 4, 13):
        ss = SentenceStream(Grounder(PASS))
        shown = []
        for i in range(0, len(text), step):
            shown += list(ss.feed(text[i:i + step]))
        shown += list(ss.close())
        assert "".join(shown) == ss.text() == batch.text()
        assert "May 14" not in "".join(shown) and "Let me know" not in "".join(shown)


# --- provider wiring ----------------------------------------------------------

def test_provider_ollama_is_first_class(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    s = Settings()
    assert provider_name(s) == "ollama"
    for task in ("chat", "rewrite", "studio", "judge"):
        llm = get_llm(s, task)
        assert isinstance(llm, OllamaLLM) and llm.model == "qwen2.5:7b-instruct"
    assert get_llm(s, "chat").base_url == "http://127.0.0.1:11434"


@pytest.mark.parametrize("host", ["10.0.0.5:11434", "http://example.com:11434", "ftp://127.0.0.1",
                                  "http://192.168.1.2"])
def test_only_this_machine_is_accepted(host, monkeypatch):
    with pytest.raises(ValueError):
        ollama_base_url(host)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", host)
    s = Settings()
    assert isinstance(get_llm(s, "chat"), LocalLLM)      # answers still work, locally
    assert get_llm(s, "studio") is None                   # extractive studio


@pytest.mark.parametrize("host", ["127.0.0.1:11434", "localhost:11434", "http://127.0.0.1:9",
                                  "0.0.0.0", "0.0.0.0:11434"])
def test_loopback_forms(host):
    # 0.0.0.0 is a common *listen* setting for OLLAMA_HOST; as a target it is
    # this machine, so it is sent to loopback rather than refused.
    assert ollama_base_url(host).startswith("http://127.0.0.1:")


def test_ipv6_loopback_is_bracketed():
    assert ollama_base_url("http://[::1]:11500") == "http://[::1]:11500"


def test_available_checks_the_model(fake):
    assert fake.llm().available()
    fake.models = ["llama3.1:8b"]
    assert not fake.llm().available()
    assert not OllamaLLM(host="127.0.0.1:{}".format(closed_port())).available()


# --- answers through the engine ----------------------------------------------

GOOD = ("The final exam is on Monday, May 11, 8:00–10:30 AM, in the regular classroom [{n}]. "
        "It is cumulative [{n}].")


def _cite_final(messages):
    ctx = messages[-1]["content"]
    for block in ctx.split("[Source ")[1:]:
        if "May 11" in block:
            return GOOD.format(n=int(block.split("]")[0]))
    return "NOT_IN_SOURCES"


def test_written_answer_is_cited_and_verified(fake, syllabus_store):
    fake.reply = _cite_final
    ans = engine(syllabus_store, fake.llm()).answer("When is the final exam?", P)
    assert ans.model == "ollama:qwen2.5:7b-instruct"
    assert "May 11" in ans.text and ans.verified_citations
    assert all(not c["weak"] for c in ans.verified_citations)
    req = fake.calls[-1]
    assert req["options"]["temperature"] == 0 and req["options"]["num_ctx"] >= 4096
    assert "NOT_IN_SOURCES" in req["messages"][-1]["content"]        # local-model rules sent


def test_invented_sentence_is_dropped(fake, syllabus_store):
    def reply(messages):
        good = _cite_final(messages)
        n = good.split("[")[1].split("]")[0]
        return good + " The exam is worth 45% of the grade [{}].".format(n)
    fake.reply = reply
    ans = engine(syllabus_store, fake.llm()).answer("When is the final exam?", P)
    assert "May 11" in ans.text and "45%" not in ans.text
    assert ans.usage["dropped_sentences"] == 1


@pytest.mark.parametrize("reply", ["", "lorem ipsum dolor sit amet consectetur [7] blah",
                                   "{\"garbage\": true}", "NOT_IN_SOURCES"])
def test_unverifiable_reply_falls_back_to_built_in_engine(fake, syllabus_store, reply):
    fake.reply = reply
    ans = engine(syllabus_store, fake.llm()).answer("When is the final exam?", P)
    assert ans.model == LOCAL_MODEL_NAME
    assert "built-in engine" in ans.reason
    assert "May 11" in ans.text                      # the extractive engine answers it


def test_server_down_falls_back(syllabus_store):
    llm = OllamaLLM(host="127.0.0.1:{}".format(closed_port()), timeout=5)
    t0 = time.monotonic()
    ans = engine(syllabus_store, llm).answer("When is the final exam?", P)
    assert time.monotonic() - t0 < 10
    assert ans.model == LOCAL_MODEL_NAME and "May 11" in ans.text
    assert "not reachable" in ans.reason


def test_http_error_falls_back(fake, syllabus_store):
    fake.status = 500
    ans = engine(syllabus_store, fake.llm()).answer("When is the final exam?", P)
    assert ans.model == LOCAL_MODEL_NAME and "May 11" in ans.text


def test_timeout_falls_back_quickly(fake, syllabus_store):
    fake.reply, fake.delay = _cite_final, 3.0
    t0 = time.monotonic()
    ans = engine(syllabus_store, fake.llm(timeout=1.0)).answer("When is the final exam?", P)
    assert time.monotonic() - t0 < 6
    assert ans.model == LOCAL_MODEL_NAME and "May 11" in ans.text


def test_off_topic_never_reaches_the_model(fake, syllabus_store):
    fake.reply = "The capital of France is Paris [1]."
    ans = engine(syllabus_store, fake.llm()).answer("What is the capital of France?", P)
    assert not ans.in_scope and fake.calls == []


def test_small_talk_does_not_call_the_model(fake, syllabus_store):
    ans = engine(syllabus_store, fake.llm()).answer("hello", P)
    assert ans.decision == ScopeDecision.SMALL_TALK and fake.calls == []


def test_stream_shows_only_verified_text(fake, syllabus_store):
    def reply(messages):
        good = _cite_final(messages)
        n = good.split("[")[1].split("]")[0]
        return "Here is what the syllabus says: " + good + " It is held on Mars [{}].".format(n)
    fake.reply = reply
    events = list(engine(syllabus_store, fake.llm()).answer_stream("When is the final exam?", P))
    names = [e for e, _ in events]
    assert names[0] == "decision" and names[-1] == "done" and "citations" in names
    shown = "".join(d["text"] for e, d in events if e == "token")
    final = events[-1][1]["answer_obj"]
    assert shown == final.text and "Mars" not in shown and "May 11" in shown
    assert sum(1 for e in names if e == "token") >= 2          # streamed in pieces


def test_stream_falls_back_when_server_is_down(syllabus_store):
    llm = OllamaLLM(host="127.0.0.1:{}".format(closed_port()), timeout=5)
    events = list(engine(syllabus_store, llm).answer_stream("When is the final exam?", P))
    shown = "".join(d["text"] for e, d in events if e == "token")
    assert events[-1][0] == "done" and "May 11" in shown
    assert events[-1][1]["answer_obj"].model == LOCAL_MODEL_NAME


def test_only_loopback_connections(fake, syllabus_store, monkeypatch):
    """The whole answer path, model included, opens no non-loopback socket."""
    seen = []
    real = socket.socket.connect

    def guard(self, addr):
        seen.append(addr)
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if host not in ("127.0.0.1", "::1"):
            raise AssertionError("non-loopback connection to {!r}".format(addr))
        return real(self, addr)

    monkeypatch.setattr(socket.socket, "connect", guard)
    fake.reply = _cite_final
    ans = engine(syllabus_store, fake.llm()).answer("When is the final exam?", P)
    list(engine(syllabus_store, fake.llm()).answer_stream("When is the final exam?", P))
    assert ans.model.startswith("ollama:") and seen
    assert all(a[0] == "127.0.0.1" for a in seen)


def test_studio_paths_fall_back_when_the_model_is_down():
    from app.core.guide import build_guide
    from app.core.overview import build_overview

    llm = OllamaLLM(host="127.0.0.1:{}".format(closed_port()), timeout=2)
    chunks = [{"id": "c1", "text": "Late assignments lose 10 percentage points per calendar day. "
               "After 4 days an assignment is no longer accepted."}]
    g = build_guide(chunks, "syllabus", llm)
    assert g["summary"] and g["generated_by"] != "llm"
    ov = build_overview([{"id": "s1", "title": "syllabus", "guide": g}], llm)
    assert ov["generated_by"] != "llm"


def test_studio_uses_the_local_model_when_it_answers(fake):
    from app.core.guide import build_guide

    fake.reply = json.dumps({"summary": "Late work loses 10 points a day [1].",
                             "topics": ["late work"], "questions": ["What is the late penalty?"]})
    chunks = [{"id": "c1", "text": "Late assignments lose 10 percentage points per calendar day."}]
    g = build_guide(chunks, "syllabus", fake.llm())
    assert fake.calls and fake.calls[-1].get("format") is not None
    assert g["summary"]


# --- through the HTTP API -----------------------------------------------------

def _api(tmp_path, monkeypatch, port):
    import importlib
    from pathlib import Path

    from fastapi.testclient import TestClient

    import app.config as config
    from app.core.llm import set_llm_override

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:{}".format(port))
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    for k in ("ANTHROPIC_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    config.reset_settings()
    set_llm_override(None)
    import app.main as main

    importlib.reload(main)
    syl = (Path(__file__).resolve().parent.parent / "examples" / "course_ta" / "cs1428_syllabus.md")
    return main, TestClient(main.app), syl.read_bytes()


def test_api_status_and_chat_with_the_local_model(fake, tmp_path, monkeypatch):
    from tests.test_m4_chat import new_chat

    fake.reply = _cite_final
    main, client, syl = _api(tmp_path, monkeypatch, fake.port)
    try:
        with client as c:
            s = c.get("/api/status").json()
            assert s["llm_provider"] == "ollama" and s["model"] == "ollama:qwen2.5:7b-instruct"
            assert "running" in s["answer_engine"] and "127.0.0.1" in s["answer_engine"]
            nb = c.post("/api/v2/notebooks", json={"title": "CS"}).json()["id"]
            c.post("/api/v2/notebooks/{}/sources?wait=true".format(nb),
                   files={"files": ("cs1428_syllabus.md", syl, "text/markdown")})
            main.jobs.drain()
            c.nb = nb
            chat = new_chat(c)
            m = c.post("/api/v2/chats/{}/messages".format(chat),
                       json={"content": "When is the final exam?"}).json()["message"]
            assert m["model"] == "ollama:qwen2.5:7b-instruct" and "May 11" in m["content"]
            assert m["citations"] and all(not x["weak"] for x in m["citations"])
            meta = c.post("/api/v2/chats/{}/messages".format(chat),
                          json={"content": "What can you do?"}).json()["message"]
            assert "local model (qwen2.5:7b-instruct)" in meta["content"]
            fake.close()                                    # model server goes away
            s = c.get("/api/status").json()
            assert "NOT reachable" in s["answer_engine"]
            m = c.post("/api/v2/chats/{}/messages".format(chat),
                       json={"content": "When is the final exam?"}).json()["message"]
            assert m["model"] == LOCAL_MODEL_NAME and "May 11" in m["content"]
    finally:
        main.services.close()
        import app.config as config
        config.reset_settings()


def test_bare_citation_markers_are_dropped():
    """A small model that answers just '[2]' or '1 [1]' must not pass the guard
    (it used to be shown as the answer); an empty report falls back."""
    g = Grounder(PASS)
    for bad in ("[2]", "1 [1]", "[1][2]", "2. [1]"):
        v = g.check(bad)
        assert not v.keep, (bad, v)
    assert not Grounder(PASS).run("[2]").kept
