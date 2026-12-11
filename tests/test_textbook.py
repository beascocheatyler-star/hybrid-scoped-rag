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
    assert "Exercises" in titles and "Exercise 5" in titles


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
