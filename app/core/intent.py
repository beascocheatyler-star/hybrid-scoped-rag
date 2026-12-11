"""Understand how students actually ask: "can u help me with a question like
help me with problem 6.5 Limiting Probabilities 402 for my source ...".

parse() strips the conversational wrapper and pulls out references to a
section ("6.5", "section 4.2"), a numbered problem/exercise ("problem 12",
"exercise 6.5"), a page ("page 402", or a bare page number after a section
title) and the title words. find_ref_hits() turns those into the passages of
that section/exercise/page, so the engine answers from the right place in the
book instead of declining because "help", "problem" and "402" are not words
the book uses near the material.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.core.citations import split_sentences
from app.core.textquality import is_clean_sentence

_LEAD = re.compile(
    r"^\s*(?:(?:hey|hi|hello|yo|ok(?:ay)?|so|um+|please|pls|plz|quick question)[,!.:\s]+)*"
    r"(?:(?:can|could|would|will)\s+(?:u|you|ya)\s+(?:please\s+|pls\s+)?"
    r"(?:help\s+me(?:\s+out)?|help|explain|walk\s+me\s+through|go\s+over|show\s+me|teach\s+me|solve|do)"
    r"(?:\s+(?:with|on|understand|out\s+with|through))?\s*"
    r"|(?:please\s+)?help\s+me(?:\s+(?:with|on|understand|out\s+with|solve|do))?\s*"
    r"|i\s+need\s+help(?:\s+(?:with|on))?\s*"
    r"|i(?:'m|\s+am)\s+stuck\s+on\s*"
    r"|(?:please\s+)?(?:explain|walk\s+me\s+through|go\s+over|teach\s+me|show\s+me|solve|do)\s+"
    r"|what(?:'s|\s+is)\s+the\s+answer\s+(?:to|for)\s*)", re.I)
_LIKE = re.compile(r"^\s*(?:a|an|the|this|my)?\s*(?:question|problem)?\s*like\s+", re.I)
_TAIL = re.compile(r"\s*\b(?:for|from|in|on)\s+(?:my|the)\s+(?:source|sources|book|textbook|text|notes|class|course|pdf)\b.*$", re.I)
_HELP = re.compile(r"\b(help|explain|walk me through|go over|teach|solve|how do i|stuck|understand|step by step)\b", re.I)

_SEC = re.compile(r"(?:\b(section|sec\.?|chapter|ch\.?|problem|prob\.?|exercise|ex\.?|question|q\.?|example|§)\s*#?\s*)?"
                  r"\b(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\b", re.I)
_NUMBERED = re.compile(r"\b(problem|prob\.?|exercise|ex\.?|question|q\.?)\s*#?\s*(\d{1,3})\b(?!\.\d)", re.I)
_CHAPTER = re.compile(r"\b(?:chapter|ch\.?)\s*(\d{1,2})\b(?!\.\d)", re.I)
_PAGE = re.compile(r"\b(?:page|pg\.?|p\.)\s*(\d{1,4})\b", re.I)
_BARE_NUM = re.compile(r"(?<![\d.])\b(\d{1,4})\b(?![\d.])")


@dataclass
class Intent:
    original: str
    text: str                                   # question without the wrapper
    sections: List[str] = field(default_factory=list)      # "6.5"
    exercises: List[Tuple[Optional[int], int]] = field(default_factory=list)  # (chapter, number)
    pages: List[int] = field(default_factory=list)
    chapter: Optional[int] = None
    title: str = ""
    wants_help: bool = False
    kind: str = ""                              # section | problem | page | ""

    @property
    def has_ref(self) -> bool:
        return bool(self.sections or self.exercises or self.pages)

    def label(self) -> str:
        if self.kind == "problem" and self.exercises:
            ch, n = self.exercises[0]
            return "problem {}{}".format("{}.".format(ch) if ch else "", n)
        if self.sections:
            return "section " + self.sections[0]
        if self.pages:
            return "page {}".format(self.pages[0])
        return ""


def strip_wrapper(q: str) -> str:
    s = " ".join(q.split())
    for _ in range(4):
        before = s
        s = _LEAD.sub("", s, count=1)
        s = _LIKE.sub("", s, count=1)
        if s == before:
            break
    s = _TAIL.sub("", s).strip(" ?.!,")
    return s


def parse(question: str) -> Intent:
    text = strip_wrapper(question)
    it = Intent(original=question, text=text or question.strip(),
                wants_help=bool(_HELP.search(question)))
    rest = text
    for m in _SEC.finditer(text):
        kw = (m.group(1) or "").lower().rstrip(".")
        num = m.group(2)
        if kw in ("problem", "prob", "exercise", "ex", "question", "q"):
            ch, n = num.split(".")[:2]
            it.exercises.append((int(ch), int(n)))
            it.kind = it.kind or "problem"
        if num not in it.sections:
            it.sections.append(num)
        it.kind = it.kind or "section"
        rest = rest.replace(m.group(0), " ")
    for m in _NUMBERED.finditer(rest):
        it.exercises.append((None, int(m.group(2))))
        it.kind = it.kind or "problem"
        rest = rest.replace(m.group(0), " ")
    m = _CHAPTER.search(rest)
    if m:
        it.chapter = int(m.group(1))
        rest = rest.replace(m.group(0), " ")
    for m in _PAGE.finditer(rest):
        it.pages.append(int(m.group(1)))
        rest = rest.replace(m.group(0), " ")
    if it.sections or it.exercises:
        # "6.5 Limiting Probabilities 402": a bare number after a reference is a page.
        for m in _BARE_NUM.finditer(rest):
            n = int(m.group(1))
            if n >= 2:
                it.pages.append(n)
                rest = rest.replace(m.group(0), " ", 1)
    it.kind = it.kind or ("page" if it.pages else "")
    it.title = " ".join(w for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", rest)
                        if w.lower() not in {"the", "a", "an", "of", "and", "section", "problem",
                                             "exercise", "page", "question", "like", "with", "me",
                                             "help", "about", "on", "in"})
    return it


# --------------------------------------------------------------------------
# Finding the passages a reference points at
# --------------------------------------------------------------------------

def _printed_pages(store, doc_id: str, cache: Dict[str, Dict[int, int]]) -> Dict[int, int]:
    if doc_id in cache:
        return cache[doc_id]
    out: Dict[int, int] = {}
    sdir = getattr(store, "source_dir", None)
    if sdir is not None:
        try:
            p = sdir(doc_id) / "pages.json"
            if p.exists():
                out = {int(k): int(v) for k, v in json.loads(p.read_text("utf-8")).items()}
        except Exception:
            out = {}
    cache[doc_id] = out
    return out


def _sec_re(num: str) -> "re.Pattern":
    return re.compile(r"(?:^|>\s|\n)\s*{}\.?\s+[A-Z]".format(re.escape(num)))


def find_ref_hits(store, intent: Intent, scope=None, limit: int = 6):
    """Chunks for the section/exercise/page the question names, best first,
    in reading order within the matched section. Empty when nothing matches."""
    from app.core.retrieval import SearchHit
    index = getattr(store, "index", None)
    if index is None or not intent.has_ref:
        return []
    lock = getattr(index, "_lock", None)
    if lock is not None:
        with lock:
            chunks = list(getattr(index, "_chunks", []))
    else:
        chunks = list(getattr(index, "_chunks", []))
    if scope is not None:
        chunks = [c for c in chunks if scope.matches(c.doc_id, c.metadata)]
    title_words = {w.lower() for w in intent.title.split() if len(w) > 3}
    cache: Dict[str, Dict[int, int]] = {}
    scored = []
    for c in chunks:
        path = c.section_path or ""
        score = 0.0
        for num in intent.sections:
            rx = _sec_re(num)
            if rx.search(path):
                score = max(score, 3.0)
            elif rx.search(c.text):
                score = max(score, 2.8)
        for ch, n in intent.exercises:
            want_ch = ch or intent.chapter
            if re.search(r"\bExercise {}\b".format(n), path) and (
                    want_ch is None or "Chapter {})".format(want_ch) in path):
                # "problem 6.5" can mean section 6.5 or exercise 5 of chapter 6;
                # the section wins when the title words point at it.
                score = max(score, 3.2 if intent.kind == "problem" and not title_words else 2.9)
        if intent.pages and c.page is not None:
            printed = _printed_pages(store, c.doc_id, cache).get(c.page)
            if c.page in intent.pages or (printed is not None and printed in intent.pages):
                score = max(score, 1.5) + (0.5 if score else 0.0)
        if score and title_words:
            hay = (path + " " + c.text[:400]).lower()
            score += 0.3 * sum(1 for w in title_words if w in hay)
        if score:
            scored.append((score, c))
    if not scored:
        return []
    best = max(s for s, _ in scored)
    top = [c for s, c in scored if s >= best - 0.25]
    first = min(top, key=lambda c: (c.doc_id, c.position))
    same = sorted((c for c in top if c.doc_id == first.doc_id), key=lambda c: c.position)
    picked = same[:limit]
    return [SearchHit(chunk=c, score=1.0, normalized=1.0, coverage=1.0) for c in picked]


def heading_of(hits, intent: Intent) -> str:
    """'6.5 Limiting Probabilities' for the matched section, if visible."""
    for num in intent.sections:
        rx = re.compile(r"(?:^|>\s|\n)\s*({}\.?\s+[A-Z][^\n>]{{2,80}})".format(re.escape(num)))
        for h in hits:
            for hay in (h.chunk.section_path or "", h.chunk.text):
                m = rx.search(hay)
                if m:
                    return " ".join(m.group(1).split())
    for h in hits:
        path = h.chunk.section_path or ""
        m = re.search(r"Exercise \d+", path)
        if m:
            return path.split(" > ")[-2] + ", " + m.group(0) if " > " in path else m.group(0)
    return ""


def page_label(store, hits, wanted: Optional[List[int]] = None) -> str:
    cache: Dict[str, Dict[int, int]] = {}
    pages = []
    for h in hits:
        p = h.chunk.page
        if p is None:
            continue
        pages.append(_printed_pages(store, h.chunk.doc_id, cache).get(p, p))
    if not pages:
        return ""
    lo, hi = min(pages), max(pages)
    for p in wanted or []:
        if lo <= p <= hi:
            return "page {}".format(p)
    return "page {}".format(lo) if lo == hi else "pages {}-{}".format(lo, hi)


_NEXT_HEADING = re.compile(r"\n\s*(?:\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\.?\s+[A-Z][^\n]{2,80}|Exercises|Problems)\s*(?:\n|$)")


def section_text(text: str, heading: str) -> str:
    """The part of a chunk from 'heading' up to the next section heading."""
    if heading and heading in text:
        text = text[text.index(heading) + len(heading):]
        m = _NEXT_HEADING.search(text)
        if m:
            text = text[: m.start()]
    return text


def explain_steps(hits, max_steps: int = 6, heading: str = "") -> List[Tuple[int, str]]:
    """(passage number, sentence) in reading order: the clean, self-contained
    sentences of the matched material, for a step-by-step walk-through.
    With heading, start at it in the chunk that contains it and stop at the
    next section heading there."""
    out: List[Tuple[int, str]] = []
    seen = set()
    started = not heading or not any(heading in h.chunk.text for h in hits)
    for i, h in enumerate(hits, start=1):
        text = h.chunk.text
        if not started:
            if heading not in text:
                continue
            started = True
            text = section_text(text, heading)
        ended = False
        if heading and i > 1:
            # The section ends at the next heading.
            m = _NEXT_HEADING.search("\n" + text)
            if m:
                text, ended = text[: max(0, m.start() - 1)], True
        for s in split_sentences(" ".join(text.split())):
            s = s.strip()
            if re.match(r"(?:example|figure|table)\s+\d", s, re.I):
                continue
            key = s.lower()[:60]
            if key in seen or not is_clean_sentence(s, min_words=5, max_words=60):
                continue
            seen.add(key)
            out.append((i, s))
            if len(out) >= max_steps:
                return out
        if ended:
            break
    return out


def exercise_text(hits, intent: Intent):
    """(passage number, text) of the exercise a 'problem N' question matched,
    or None when the match is a section rather than an exercise."""
    for k, h in enumerate(hits, start=1):
        m = re.search(r"Exercise (\d+)", h.chunk.section_path or "")
        if not m:
            continue
        n = m.group(1)
        if not any(str(e[1]) == n for e in intent.exercises):
            continue
        t = h.chunk.text
        mm = re.search(r"(?:^|\n)\s*{}\.\s+(.+?)(?=\n\s*\d{{1,3}}\.\s|\Z)".format(n), t, re.S)
        body = " ".join((mm.group(1) if mm else t).split())
        if len(body) > 700:
            body = body[:700].rsplit(" ", 1)[0] + "..."
        return k, body
    return None
