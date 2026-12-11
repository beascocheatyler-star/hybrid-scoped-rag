"""Is a sentence clean enough to show a student on its own?

Used by the quiz/flashcard generators and the step-by-step explainer so they
never show raw PDF debris such as "pendent of all the other random variables
... P{N = i}=lambda_i ... 734 Introduction to Probability Models ... Example
11.16." Rules follow common cloze/question-generation practice: pick complete,
self-contained, informative sentences and skip ones with heavy formula
content, dangling references, or no main clause.
"""

from __future__ import annotations

import re

MATH_CHARS = set("=<>{}[]|^_\\\u2211\u220f\u222b\u2264\u2265\u2260\u2248\u221e\u2208\u2282\u222a\u2229\u00b1\u00d7\u00f7\u221a\u2202\u2192\u2190\u21d2\u2200\u2203\u25a0\u25a1")
GREEK = re.compile("[\u0370-\u03ff]")
# Openers that point at something the reader cannot see in a lone sentence.
DANGLING = re.compile(
    r"^(this|that|these|those|it|they|thus|hence|therefore|so|then|also|and|but|or|"
    r"similarly|consequently|moreover|furthermore|now|here|in addition|as a result|"
    r"applying|using|substituting|from|by|since|because|where|which|whereas)\b", re.I)
TRAILING_REF = re.compile(r"(?:\u25a0|\u25a1)|\b(?:example|figure|table|exercise|proposition|theorem|lemma|equation)\s+\d+(?:\.\d+)*\.?\s*$", re.I)
RUNNING_HEADER = re.compile(r"\b\d{1,4}\s+introduction to\b|\bintroduction to [a-z ]+ models\s+\d{1,4}\b", re.I)


def math_ratio(s: str) -> float:
    if not s:
        return 1.0
    n = sum(1 for ch in s if ch in MATH_CHARS) + len(GREEK.findall(s))
    return n / max(1, len(s))


def is_clean_sentence(s: str, min_words: int = 6, max_words: int = 45) -> bool:
    s = s.strip()
    words = s.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if not s[0].isupper() or s[-1] not in ".!?":
        return False
    if DANGLING.match(s) or TRAILING_REF.search(s) or RUNNING_HEADER.search(s):
        return False
    if math_ratio(s) > 0.02:
        return False
    # Mostly real words: formulas written in ASCII ("Var(Y) >= Var(E[Y|N])").
    wordish = sum(1 for w in words if re.fullmatch(r"[A-Za-z][a-z'\-]*[.,;:!?]?", w))
    if wordish / len(words) < 0.7:
        return False
    if re.search(r"\w\(\w*[\[|(]", s):        # f(E[Y|...]) style nesting
        return False
    return True
