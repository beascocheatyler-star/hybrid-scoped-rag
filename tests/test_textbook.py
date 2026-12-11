"""Textbook PDFs (Tyler's Ross 'Introduction to Probability Models' report):
running headers, page numbers, hyphenation, section/exercise headings,
problem/section/page questions, clean quiz items, web fallback, friendly
wording. Synthetic pages stand in for the real PDF (no network, no PDF lib)."""

from app.core import extract as ex
from app.core.chunking import chunk_text
from app.core.pdfclean import clean_pages


def _header(n):
    return "{} Introduction to Probability Models".format(n) if n % 2 == 0 \
        else "Markov Chains {}".format(n)


BODIES = {
    400: "4.4 Classification of States\nState j is said to be accessible from state i if the chain can\nreach j starting in i. Two states that are accessible to each other communicate.",
    401: "A class of states is closed when the chain cannot leave it. The chain is irre-\nducible when there is only one class.",
    402: "6.5 Limiting Probabilities\nFor an irreducible ergodic Markov chain the limit of the n-step transition\nprobabilities exists and is inde-\npendent of the initial state. The limiting probability of state j is the\nlong-run proportion of time that the process spends in state j.",
    403: "The limiting probabilities are the unique nonnegative solution of the balance equations, and they sum to one. A chain that is positive recurrent and aperiodic is called ergo-",
    404: "dic. Example 11.16 shows a computation.\nVar(Y) >= Var(E[Y|N,ZN ]) >= Var(E[E[Y|N,ZN ]|Z1,...])\nExercises\n1. Show that a finite irreducible chain is positive recurrent.\n5. Find the limiting probabilities of the three-state chain in Example 4.12.",
    405: "6.6 Time Reversibility\nA stationary chain is time reversible when the rate from i to j equals the rate from j to i.",
}


def textbook_pages():
    return [(i + 1, "{}\n{}\n{}".format(_header(n), BODIES[n], n)) for i, n in enumerate(sorted(BODIES))]


def test_headers_page_numbers_and_hyphenation_are_cleaned():
    pages, headings, printed = clean_pages(textbook_pages())
    text = "\n".join(t for _, t in pages)
    assert "Introduction to Probability Models" not in text
    assert "Markov Chains 40" not in text
    assert "independent of the initial state" in text and "inde-" not in text
    assert "irreducible when" in text           # hyphen across a line
    assert "ergo-" not in text and pages[4][1].startswith("ergodic.")  # across a page break
    assert printed[3] == 402 and printed[1] == 400
    titles = [h[3] for h in headings]
    assert "6.5 Limiting Probabilities" in titles and "6.6 Time Reversibility" in titles
    assert "Exercises (Chapter 6)" in titles and "Exercise 5" in titles


def test_ligatures_are_expanded():
    pages, _, _ = clean_pages([(1, "The \ufb01rst e\ufb00ect\u00ad is de\ufb01ned.")])
    assert pages[0][1] == "The first effect is defined."


def test_pdf_doc_keeps_sections_and_pages(monkeypatch):
    monkeypatch.setattr(ex, "_pdf_pages", lambda data: textbook_pages())
    doc = ex.extract_doc("ross.pdf", b"%PDF-fake")
    at = doc.text.index("The limiting probability of state j")
    assert doc.page_at(at) == 3
    assert doc.section_at(at).endswith("6.5 Limiting Probabilities")
    ex5 = doc.text.index("5. Find the limiting")
    assert doc.section_at(ex5).endswith("Exercise 5")
    assert doc.printed_pages[3] == 402


def test_no_chunk_starts_mid_word():
    vocab = {"is", "independent", "of", "everything", "else", "here."}
    words = " ".join("word{} is independent of everything else here.".format(i) for i in range(300))
    for c in chunk_text(words, 300, 80)[1:]:
        first = c.split()[0]
        assert first in vocab or first.startswith("word"), c[:30]


# --------------------------------------------------------------------------
# End to end through the API: Tyler's two examples on a synthetic textbook
# --------------------------------------------------------------------------

import importlib
import json as _json

import pytest
from fastapi.testclient import TestClient

from app.core.intent import parse, strip_wrapper
from app.core.textquality import is_clean_sentence
from app.core.llm import set_llm_override
from tests.test_m4_chat import new_chat, sse_events

TYLER = ("can u help me with a question like help me with problem 6.5 Limiting Probabilities 402 "
         "for my source intruduction for probility")

FILLER = [
    "Chapter 4 begins with the basic vocabulary of stochastic processes and discrete time.",
    "A stochastic process is a collection of random variables indexed by time.",
    "The transition probability gives the chance of moving from one state to another in one step.",
    "Random walks are a classic example of a Markov chain on the integers.",
    "Branching processes model the growth of populations over generations.",
]


def book_pages():
    pages = textbook_pages()
    extra = []
    for k in range(6):
        n = 406 + k
        extra.append((len(pages) + k + 1, "{}\n{}\n{}".format(_header(n), " ".join(FILLER[(k + j) % 5] for j in range(4)), n)))
    return pages + extra


def test_intent_strips_the_wrapper_and_finds_references():
    it = parse(TYLER)
    assert it.text == "problem 6.5 Limiting Probabilities 402"
    assert it.sections == ["6.5"] and it.pages == [402] and it.title == "Limiting Probabilities"
    assert parse("help me with problem 5 in chapter 6").exercises == [(None, 5)]
    assert parse("help me with problem 5 in chapter 6").chapter == 6
    assert parse("what is on page 88?").pages == [88]
    assert strip_wrapper("can you explain the late work policy?") == "the late work policy"
    assert not parse("What is a Markov chain?").has_ref


def test_tylers_quiz_fragment_is_rejected():
    frag = ("pendent of all the other random variables under consideration and such that "
            "P{N = i}=\u03bbi,i\u2265 1 Applying the conditional variance formula twice yields "
            "Var(Y) \u2265 Var(E[Y|N,ZN ]) \u2265 Var(E[E[Y|N,ZN ]|Z1,...]) 734 Introduction to "
            "Probability Models = Var (\u2211 i \u03bbiE[Y|Zi] ) \u25a0 Example 11.16.")
    assert not is_clean_sentence(frag)
    assert is_clean_sentence("The limiting probability of state j is the long-run proportion of time "
                             "that the process spends in state j.")


def _client(tmp_path, monkeypatch, web):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEB_FALLBACK", "on" if web else "off")
    for k in ("ANTHROPIC_API_KEY", "OPENAI_BASE_URL", "LLM_PROVIDER", "SEARXNG_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ex, "_pdf_pages", lambda data: book_pages())
    import app.config as config
    import app.core.embedding as embedding
    config.reset_settings()
    embedding.reset_embedder()
    set_llm_override(None)
    import app.main as main
    importlib.reload(main)
    return main


@pytest.fixture
def book(tmp_path, monkeypatch):
    main = _client(tmp_path, monkeypatch, web=False)
    with TestClient(main.app) as c:
        c.nb = c.post("/api/v2/notebooks", json={"title": "Probability"}).json()["id"]
        r = c.post("/api/v2/notebooks/{}/sources?wait=true".format(c.nb),
                   files={"files": ("Introduction to Probability Models -- Sheldon M. Ross -- ( WeLib.org ) 2.pdf",
                                    b"%PDF-1.4 fake", "application/pdf")})
        assert r.status_code in (200, 201, 202), r.text
        main.jobs.drain()
        c.main = main
        yield c
    main.services.close()


def _post(c, chat, content):
    r = c.post("/api/v2/chats/{}/messages".format(chat), json={"content": content})
    assert r.status_code == 200, r.text
    return r.json()["message"]


def test_tylers_problem_question_is_answered_step_by_step(book):
    m = _post(book, new_chat(book), TYLER)
    text = m["content"]
    assert m["decision"] == "in_scope", (m["decision"], text)
    assert "6.5 Limiting Probabilities" in text and "page 402" in text
    assert "long-run proportion of time" in text
    assert "step by step" in text and "1. " in text
    assert "won't guess" not in text and "couldn't find" not in text.lower()
    assert m["citations"] and all(not c["weak"] for c in m["citations"])
    assert all(c.get("page") for c in m["citations"])
    print(text)


def test_streamed_problem_question_matches(book):
    r = book.post("/api/v2/chats/{}/messages/stream".format(new_chat(book)), json={"content": TYLER})
    ev = sse_events(r.text)
    done = [d for e, d in ev if e == "done"][0]["message"]
    assert done["decision"] == "in_scope" and "6.5 Limiting Probabilities" in done["content"]
    dec = [d for e, d in ev if e == "decision"][0]
    assert dec["reference"] == "problem 6.5"


def test_exercise_question_quotes_the_exercise(book):
    m = _post(book, new_chat(book), "help me with problem 5 in chapter 6")
    assert m["decision"] == "in_scope", m["content"]
    assert "Find the limiting probabilities of the three-state chain" in m["content"]


def test_quiz_items_are_clean_sentences(book):
    r = book.post("/api/v2/notebooks/{}/artifacts?wait=true".format(book.nb),
                  json={"type": "quiz", "params": {"quantity": "standard", "types": ["fill_blank"]}})
    assert r.status_code in (200, 201, 202), r.text
    book.main.jobs.drain()
    data = book.get("/api/v2/artifacts/{}".format(r.json()["artifact"]["id"])).json()
    items = (data.get("content") or {}).get("items") or []
    assert items, data
    for it in items:
        for field in ("question", "rationale"):
            t = it[field]
            assert "Introduction to Probability Models" not in t and "Var(" not in t
            assert "Example 11.16" not in t and "\u25a0" not in t
        assert it["rationale"][0].isupper()


def test_friendly_decline_without_web(book):
    m = _post(book, new_chat(book), "What does the course say about Bayesian neural networks?")
    assert m["decision"] in ("out_of_scope",)
    assert "won't guess" not in m["content"]


WIKI_SEARCH = {"query": {"search": [{"title": "Nash equilibrium", "snippet": "a <b>solution</b> concept"}]}}
WIKI_SUMMARY = {"extract": "In game theory, the Nash equilibrium is the most commonly used solution concept "
                          "for non-cooperative games. No player gains by changing strategy alone."}


def test_web_fallback_is_labelled_with_links(tmp_path, monkeypatch):
    from app.core import websearch
    calls = []

    def fake_fetch(url):
        calls.append(url)
        if "list=search" in url:
            return _json.dumps(WIKI_SEARCH)
        if "page/summary" in url:
            return _json.dumps(WIKI_SUMMARY)
        return None

    monkeypatch.setattr(websearch, "_fetch", fake_fetch)
    main = _client(tmp_path, monkeypatch, web=True)
    with TestClient(main.app) as c:
        c.nb = c.post("/api/v2/notebooks", json={"title": "Probability"}).json()["id"]
        c.post("/api/v2/notebooks/{}/sources?wait=true".format(c.nb),
               files={"files": ("ross.pdf", b"%PDF-1.4 fake", "application/pdf")})
        main.jobs.drain()
        m = _post(c, new_chat(c), "can you help me understand what a Nash equilibrium is in game theory")
        assert m["decision"] == "web", m
        assert "From the web, not your sources" in m["content"]
        assert "https://en.wikipedia.org/wiki/Nash_equilibrium" in m["content"]
        assert "isn't in *ross*" in m["content"]
        assert calls and all("Nash" in u or "nash" in u.lower() for u in calls)
        # Book questions still come from the book, not the web.
        m2 = _post(c, new_chat(c), TYLER)
        assert m2["decision"] == "in_scope"
        r = c.post("/api/v2/chats/{}/messages/stream".format(new_chat(c)),
                   json={"content": "what is a Nash equilibrium in game theory"})
        ev = sse_events(r.text)
        dec = [d for e, d in ev if e == "decision"][0]
        assert dec["web_lookup"] is True and dec["refusal"] is None
        done = [d for e, d in ev if e == "done"][0]["message"]
        assert done["decision"] == "web"
    main.services.close()
