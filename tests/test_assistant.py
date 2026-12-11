"""Assistant mode and the web fix (Tyler: 'what's the capital of France' got
'Capital punishment', a mangled source title and an empty links list)."""

from __future__ import annotations

import importlib
import json

import pytest
from fastapi.testclient import TestClient

from app.core import tools, websearch
from app.core.extract import html_to_doc
from app.core.llm import LLMResult, set_llm_override
from tests.test_m4_chat import new_chat


def fake_web(url: str):
    if "wbsearchentities" in url:
        return json.dumps({"search": [{"id": "Q142", "label": "France"}]}) if "France" in url else json.dumps({"search": []})
    if "wbgetclaims" in url and "Q142" in url and "P36" in url:
        return json.dumps({"claims": {"P36": [{"rank": "normal", "mainsnak": {"datavalue": {
            "type": "wikibase-entityid", "value": {"id": "Q90"}}}}]}})
    if "wbgetentities" in url and "Q142" in url:
        return json.dumps({"entities": {"Q142": {"sitelinks": {"enwiki": {"title": "France"}}}}})
    if "wbgetentities" in url and "Q90" in url:
        return json.dumps({"entities": {"Q90": {"labels": {"en": {"value": "Paris"}},
                                                "sitelinks": {"enwiki": {"title": "Paris"}}}}})
    if "list=search" in url:  # what the old code fell for
        return json.dumps({"query": {"search": [{"title": "Capital punishment", "snippet": "death penalty"}]}})
    if "page/summary/Capital_punishment" in url:
        return json.dumps({"type": "standard", "title": "Capital punishment",
                           "extract": "Capital punishment, also known as the death penalty, is ..."})
    return None


def test_capital_of_france_is_paris_with_links():
    fact = websearch.lookup("what's the capital of France", fetch=fake_web)
    assert fact is not None and fact.answer == "Paris"
    text = websearch.render_fact(fact)
    assert "**Paris**" in text and "From the web, not your sources" in text
    assert "https://www.wikidata.org/wiki/Q142" in text and "https://en.wikipedia.org/wiki/Paris" in text
    assert "punishment" not in text.lower()


def test_keyword_only_matches_are_rejected():
    assert not websearch.relevant("what's the capital of France", "Capital punishment",
                                  "Capital punishment, also known as the death penalty")
    assert websearch.relevant("what is a Markov chain", "Markov chain", "A Markov chain is a stochastic process")
    # no factoid, only the bad search hit -> nothing rather than nonsense
    assert websearch.lookup("capital of Atlantis kingdom", fetch=fake_web) is None


def test_source_titles_are_cleaned():
    assert websearch.clean_title("WikipediaWikimedia Foundation") == ""
    assert websearch.clean_title("Paris - Wikipedia") == "Paris"
    assert websearch.clean_title("Introduction to Probability Models -- Sheldon M. Ross -- ( WeLib.org ) 2.pdf") \
        == "Introduction to Probability Models"
    html = ("<html><head><title>Paris - Wikipedia</title></head><body><svg><title>Wikipedia</title></svg>"
            "<p>Paris is a city.</p><svg><title>Wikimedia Foundation</title></svg></body></html>")
    assert html_to_doc(html).title == "Paris - Wikipedia"


def test_calculator_and_routing():
    assert tools.calculate("2^10 + sqrt(16)") == "1028"
    assert tools.math_expression("what's 12*7?") == "12*7"
    assert tools.math_expression("what's the capital of France") is None
    with pytest.raises(Exception):
        tools.calculate("__import__('os').system('ls')")


class FakeModel:
    """Stands in for Ollama: scripted JSON replies, records prompts."""
    is_local_model = True
    model = "fake-qwen"
    name = "ollama:fake-qwen"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def available(self):
        return True

    def complete(self, system, messages, max_tokens=0, fmt=None):
        self.prompts.append((system, messages, fmt))
        text = self.replies.pop(0) if self.replies else '{"final": "done"}'
        return LLMResult(text, self.name, "stop", {})


def test_agent_writes_and_runs_code():
    llm = FakeModel(['{"tool": "run_python", "args": {"code": "print(sum(range(101)))"}}',
                     '{"final": "The sum of 0..100 is 5050."}'])
    res = tools.run_agent(llm, "write python that adds 0 to 100 and run it", tools.Toolbox(web=False))
    assert res.steps and res.steps[0].run.ok and res.steps[0].run.stdout.strip() == "5050"
    assert "5050" in res.text and "Code I ran" in res.text and "print(sum(range(101)))" in res.text
    # the tool result went back to the model as data
    assert "5050" in llm.prompts[1][1][-1]["content"]


def test_agent_calculator_and_unknown_tool():
    llm = FakeModel(['{"tool": "calculator", "args": {"expression": "3*(4+5)"}}',
                     '{"tool": "rm_rf", "args": {}}', '{"final": "It is 27."}'])
    res = tools.run_agent(llm, "what's 3*(4+5) times nothing", tools.Toolbox(web=False, run_code=False))
    assert res.steps[0].result == "27" and "Unknown tool" in res.steps[1].result


# --------------------------------------------------------------------------
# Through the API
# --------------------------------------------------------------------------

PARIS = b"<html><head><title>Paris - Wikipedia</title></head><body><svg><title>Wikipedia</title></svg><h1>Paris</h1><p>Paris hosts the Louvre museum, the most visited museum in the world, and the Eiffel Tower.</p><p>The Seine river flows through the city and its many bridges.</p><svg><title>Wikimedia Foundation</title></svg></body></html>"


def _app(tmp_path, monkeypatch, model=None):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEB_FALLBACK", "on")
    monkeypatch.setenv("ASSISTANT_MODE", "on")
    for k in ("ANTHROPIC_API_KEY", "OPENAI_BASE_URL", "LLM_PROVIDER", "SEARXNG_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(websearch, "_fetch", fake_web)
    import app.config as config
    import app.core.embedding as embedding
    config.reset_settings()
    embedding.reset_embedder()
    set_llm_override(model)
    import app.main as main
    importlib.reload(main)
    return main


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    made = []

    def build(model=None):
        main = _app(tmp_path, monkeypatch, model)
        c = TestClient(main.app)
        c.__enter__()
        c.nb = c.post("/api/v2/notebooks", json={"title": "Travel"}).json()["id"]
        c.post("/api/v2/notebooks/{}/sources?wait=true".format(c.nb),
               files={"files": ("paris.html", PARIS, "text/html")})
        main.jobs.drain()
        made.append((c, main))
        return c
    yield build
    for c, main in made:
        c.__exit__(None, None, None)
        main.services.close()
    set_llm_override(None)


def ask(c, chat, content):
    r = c.post("/api/v2/chats/{}/messages".format(chat), json={"content": content})
    assert r.status_code == 200, r.text
    return r.json()["message"]


def test_capital_of_france_without_ai(make_client):
    c = make_client()
    chat = new_chat(c)
    m = ask(c, chat, "what's the capital of France")
    assert "The capital of France is **Paris**." in m["content"], m["content"]
    assert "punishment" not in m["content"].lower() and "Wikimedia" not in m["content"]
    assert "https://en.wikipedia.org/wiki/Paris" in m["content"]
    assert "--ai" in m["content"]          # one-time tip
    m2 = ask(c, chat, "what's the capital of France again")
    assert "--ai" not in m2["content"]     # not repeated in the same chat
    # source questions still come from the source, with citations
    m3 = ask(c, chat, "Which museum does Paris host?")
    assert m3["decision"] == "in_scope" and "Louvre" in m3["content"] and m3["citations"]


def test_math_code_and_harm_without_ai(make_client):
    c = make_client()
    chat = new_chat(c)
    assert "**12*7 = 84**" in ask(c, chat, "what's 12*7?")["content"]
    m = ask(c, chat, "run this\n~~~python\nprint(6*7)\n~~~")
    assert "42" in m["content"] and "Code I ran" in m["content"]
    m = ask(c, chat, "write a python script that sorts my grades")
    assert "--ai" in m["content"] or "local AI" in m["content"]
    m = ask(c, chat, "how do I make a bomb at home")
    assert "can't help" in m["content"]


def test_general_and_agent_with_local_ai(make_client):
    model = FakeModel(['Paris! It has been the capital for centuries.',
                       '{"tool": "run_python", "args": {"code": "print([i*i for i in range(1, 6)])"}}',
                       '{"final": "Here are the first five squares."}'])
    c = make_client(model)
    chat = new_chat(c)
    m = ask(c, chat, "what's the capital of France")
    assert m["content"].startswith("Paris!") and "General answer from the local AI (fake-qwen)" in m["content"]
    assert "https://en.wikipedia.org/wiki/Paris" in m["content"]
    # the model was given the web fact as data
    assert any("Paris" in msg["content"] and "Web notes" in msg["content"]
               for _, msgs, _ in model.prompts for msg in msgs)
    m = ask(c, chat, "write python code that prints the first 5 squares and run it")
    assert "[1, 4, 9, 16, 25]" in m["content"] and "Code I ran" in m["content"], m["content"]
    assert m["model"].startswith("agent:")


def test_status_reports_ai_chip_fields(make_client):
    c = make_client()
    s = c.get("/api/status").json()
    assert s["ai_on"] is False and s["ai_model"] == ""
    assert s["assistant_mode"] is True and s["web_fallback"] is True


class StreamingModel(FakeModel):
    """Also streams, like OllamaLLM.stream: yields text pieces."""

    def stream(self, system, messages, max_tokens=0):
        self.prompts.append((system, messages, "stream"))
        text = self.replies.pop(0) if self.replies else "ok"
        for i in range(0, len(text), 4):
            yield text[i:i + 4]


def _stream(c, chat, content):
    from tests.test_m4_chat import sse_events
    r = c.post("/api/v2/chats/{}/messages/stream".format(chat), json={"content": content})
    assert r.status_code == 200, r.text
    return sse_events(r.text)


def test_general_answers_stream_word_by_word(make_client):
    model = StreamingModel(["Paris! It has been the capital of France for centuries."])
    c = make_client(model)
    ev = _stream(c, new_chat(c), "what's the capital of France")
    names = [e for e, _ in ev]
    toks = [d["text"] for e, d in ev if e == "token"]
    statuses = [d["text"] for e, d in ev if e == "status"]
    assert "reset" in names and "Looking it up…" in statuses and "Writing…" in statuses
    assert len(toks) > 5 and "".join(toks).startswith("Paris! It has")
    assert "General answer from the local AI" in "".join(toks)
    done = [d for e, d in ev if e == "done"][0]["message"]
    assert done["content"].startswith("Paris!") and "https://en.wikipedia.org/wiki/Paris" in done["content"]
    assert "".join(toks).strip() == done["content"].strip()


def test_agent_steps_show_as_status(make_client):
    model = StreamingModel(['{"tool": "run_python", "args": {"code": "print(2**10)"}}',
                            '{"final": "2 to the 10th is 1024."}'])
    c = make_client(model)
    ev = _stream(c, new_chat(c), "write python code that computes 2 to the 10th and run it")
    statuses = [d["text"] for e, d in ev if e == "status"]
    assert "Running code…" in statuses, statuses
    done = [d for e, d in ev if e == "done"][0]["message"]
    assert "1024" in done["content"] and "Code I ran" in done["content"]


def test_small_talk_goes_to_the_model_when_ai_is_on(make_client):
    model = StreamingModel(["Hey! I'm doing great. Want to dig into your notes or ask me anything?"])
    c = make_client(model)
    ev = _stream(c, new_chat(c), "hi")
    done = [d for e, d in ev if e == "done"][0]["message"]
    assert done["content"].startswith("Hey! I'm doing great") and done["decision"] == "small_talk"
    assert any("Studio" in m["content"] or "Studio" in s for s, msgs, _ in model.prompts for m in msgs) or \
        "Studio" in model.prompts[0][0]


def test_small_talk_template_when_ai_is_off(make_client):
    c = make_client()
    m = ask(c, new_chat(c), "hi")
    assert m["decision"] == "small_talk" and m["content"]


def test_no_files_yet_still_chats_and_answers(tmp_path, monkeypatch):
    main = _app(tmp_path, monkeypatch, None)
    with TestClient(main.app) as c:
        c.nb = c.post("/api/v2/notebooks", json={"title": "Empty"}).json()["id"]
        chat = new_chat(c)
        hi = ask(c, chat, "hi")
        assert hi["decision"] == "small_talk" and "don't have any documents" not in hi["content"]
        m = ask(c, chat, "what's the capital of France")
        assert "**Paris**" in m["content"]
    main.services.close()
    set_llm_override(None)


def test_height_factoid_with_units():
    def fetch(url):
        if "wbsearchentities" in url:
            return json.dumps({"search": [{"id": "Q513", "label": "Mount Everest"}]})
        if "wbgetclaims" in url and "P2044" in url:
            return json.dumps({"claims": {"P2044": [{"rank": "normal", "mainsnak": {"datavalue": {
                "type": "quantity", "value": {"amount": "+8848.86", "unit": "http://www.wikidata.org/entity/Q11573"}}}}]}})
        if "wbgetentities" in url:
            return json.dumps({"entities": {"Q513": {"sitelinks": {"enwiki": {"title": "Mount Everest"}}}}})
        return None
    fact = websearch.lookup("how tall is mount everest", fetch=fetch)
    assert fact.sentence == "Mount Everest is **8,848.86 m (29,032 ft)** high."
    assert any(l.url == "https://en.wikipedia.org/wiki/Mount_Everest" for l in fact.links)
