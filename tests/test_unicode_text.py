"""Sentence splitting, topics and cloze terms work beyond ASCII."""

from __future__ import annotations

import random

from app.core import local_llm as L
from app.core.citations import split_sentences
from app.core.embedding import HashingEmbedder
from app.core.guide import _top_terms
from app.core.studio import _key_term


def test_sentences_starting_with_accented_or_cyrillic_capitals_split():
    assert split_sentences("Él llegó tarde. Él se fue.") == ["Él llegó tarde.", "Él se fue."]
    assert split_sentences("Затем пришёл. Это всё.") == ["Затем пришёл.", "Это всё."]
    assert split_sentences("Ça va. Über alles.") == ["Ça va.", "Über alles."]


def test_cjk_full_stops_split_without_spaces():
    assert split_sentences("東京は日本の首都です。人口は多い。大阪も大きい！") == [
        "東京は日本の首都です。", "人口は多い。", "大阪も大きい！"]


def test_lowercase_continuation_and_abbreviations_still_join():
    assert split_sentences("It is approx. three hours. Dr. A. Reyes teaches.") == [
        "It is approx. three hours.", "Dr. A. Reyes teaches."]
    assert split_sentences("Week sixteen. [2] Next one.") == ["Week sixteen [2].", "Next one."]


def test_guide_topics_keep_accented_words():
    text = ("La política de devolución permite devolver artículos. "
            "La política de devolución exige el recibo. Los artículos dañados se reemplazan.")
    terms = _top_terms(text, 6)
    assert any("política" in t for t in terms)
    assert all("pol" != t for t in terms)


def test_cloze_term_can_be_a_non_ascii_word():
    term = _key_term("La fotosíntesis ocurre en los cloroplastos.", "easy", random.Random(0))
    assert term == "fotosíntesis"


def test_local_engine_answers_a_spanish_question_from_a_spanish_source():
    src = ("## Devoluciones\n\nLos clientes pueden devolver artículos en un plazo de 30 días. "
           "Él reembolso se emite en cinco días hábiles.")
    r = L.answer_from_passages("¿En qué plazo se pueden devolver artículos?",
                               [L.Passage(1, src, "politica.md")], HashingEmbedder(256))
    assert not r.declined and "30 días [1]" in r.text
