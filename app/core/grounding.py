"""Grounding guard for answers written by a local model (LLM_PROVIDER=ollama).

The model only ever sees the retrieved passages, numbered [1]..[k]. Before a
sentence reaches the user it must pass these checks, sentence by sentence:

1. Its citation markers point at passages that were provided (others are
   removed, as the citation verifier does).
2. Every number in it (digits, or number words in the passage such as
   "three") occurs in the passages it cites: a changed date or amount is the
   most damaging kind of hallucination and the easiest to catch exactly.
3. It is supported by a cited passage: the verifier's lexical + embedding
   score (``citations.support_score``) reaches the support floor, or, with a
   neural meaning model, its cosine to the best-matching sentence of a cited
   passage reaches ``MEANING_SUPPORT`` (this is what lets an answer in
   Spanish be checked against an English source).
4. A sentence without a marker is kept only if it states nothing (short
   connective text such as "Here is what the syllabus says:"); a factual one
   is kept only if a passage supports it strongly, and then gets that
   passage's marker. Otherwise it is dropped.

Dropped sentences are reported, never shown. If nothing cited survives, the
caller falls back to the built-in extractive engine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence

from app.core.citations import (SUPPORT_FLOOR_DEFAULT, _MARKER, _content, markers_in,
                                split_sentences, support_score)

# Cosine (sentence vs best passage sentence) with the neural meaning model at
# or above which a sentence counts as supported even without shared words.
# Set on the dev split of eval/datasets/qa.jsonl (docs/local-ai.md).
MEANING_SUPPORT = 0.70
# An unmarked factual sentence needs this much plain support to be kept.
UNMARKED_SUPPORT = 0.65
# Fewer content words than this, and no digits: connective text, no claim.
FILLER_MAX_WORDS = 4

_DIGITS = re.compile(r"\d+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*+]|\d{1,2}[.)])\s+")

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
          "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_WORDNUM: Dict[str, int] = {w: i for i, w in enumerate(_UNITS)}
_WORDNUM.update(_TENS)
_WORDNUM.update({"hundred": 100, "thousand": 1000, "million": 1000000})
_WORD_RE = re.compile(r"[a-z]+(?:[- ][a-z]+)?")


def _numbers_in_passage(text: str) -> set:
    """Digit runs plus the values of spelled-out numbers ("thirty five" -> 35,
    "three" -> 3, "four-fifths" -> 4 and 5)."""
    out = {d.lstrip("0") or "0" for d in _DIGITS.findall(text)}
    low = text.lower()
    for m in re.finditer(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](one|two|three|four|five|six|seven|eight|nine)\b", low):
        out.add(str(_TENS[m.group(1)] + _WORDNUM[m.group(2)]))
    for w in re.findall(r"[a-z]+", low):
        if w in _WORDNUM:
            out.add(str(_WORDNUM[w]))
        elif w.endswith("ths") and w[:-1] in ("fifth", "fourth", "sixth", "tenth"):
            pass
    for w, n in (("half", 2), ("halves", 2), ("third", 3), ("thirds", 3), ("fourth", 4),
                 ("fourths", 4), ("quarter", 4), ("fifth", 5), ("fifths", 5), ("double", 2),
                 ("twice", 2), ("first", 1), ("second", 2), ("dozen", 12)):
        if re.search(r"\b" + w + r"\b", low):
            out.add(str(n))
    return out


def numbers_ok(sentence: str, passages: Sequence[str]) -> bool:
    """Every digit run of ``sentence`` occurs (as a number) in ``passages``."""
    nums = {d.lstrip("0") or "0" for d in _DIGITS.findall(_MARKER.sub("", sentence))}
    if not nums:
        return True
    have: set = set()
    for p in passages:
        have |= _numbers_in_passage(p)
    return nums <= have


@dataclass
class Verdict:
    text: str                 # sentence with valid markers (possibly one added)
    keep: bool
    cited: bool               # carries >= 1 valid marker
    reason: str = ""
    support: float = 0.0


@dataclass
class GroundingReport:
    kept: List[Verdict] = field(default_factory=list)
    dropped: List[Verdict] = field(default_factory=list)

    @property
    def cited_count(self) -> int:
        return sum(1 for v in self.kept if v.cited)

    def text(self) -> str:
        out = ""
        for v in self.kept:
            if not out:
                out = v.text
            elif _LIST_PREFIX.match(v.text):
                out += "\n" + v.text
            else:
                out += " " + v.text
        return out.strip()


class Grounder:
    """Checks model sentences against the passages it was shown."""

    def __init__(self, passages: Sequence[str], embedder=None,
                 support_floor: float = SUPPORT_FLOOR_DEFAULT,
                 meaning_support: float = MEANING_SUPPORT):
        self.passages = list(passages)
        self.embedder = embedder
        self.floor = support_floor
        self.meaning_support = meaning_support
        self.semantic = embedder is not None and not str(getattr(embedder, "name", "")).startswith("hashing")
        self._pvec: Dict[int, object] = {}
        self._psent: Dict[int, tuple] = {}

    # -- scoring helpers ------------------------------------------------
    def _support(self, sentence: str, n: int) -> float:
        text = self.passages[n - 1]
        vec = None
        if self.embedder is not None:
            if n not in self._pvec:
                self._pvec[n] = self.embedder.embed(text)
            vec = self._pvec[n]
        return support_score(sentence, text, self.embedder, passage_vec=vec)

    def meaning(self, sentence: str, n: int) -> float:
        """Cosine of ``sentence`` to the closest sentence of passage n (neural
        meaning model only; 0 otherwise)."""
        if not self.semantic:
            return 0.0
        from app.core.embedding import cosine

        if n not in self._psent:
            sents = [s for s in split_sentences(self.passages[n - 1]) if len(s) > 3][:80] or [self.passages[n - 1]]
            self._psent[n] = (sents, self.embedder.embed_batch(sents))
        _, vecs = self._psent[n]
        q = self.embedder.embed(sentence)
        return max((cosine(q, v) for v in vecs), default=0.0)

    # -- the check --------------------------------------------------------
    def check(self, raw: str) -> Verdict:
        k = len(self.passages)
        ms: List[int] = []
        for n in markers_in(raw):
            if 1 <= n <= k and n not in ms:
                ms.append(n)
        # drop invalid markers, keep valid ones where they were
        def fix(m):
            keep = [int(x) for x in m.group(1).split(",") if 1 <= int(x.strip()) <= k]
            return "".join("[{}]".format(n) for n in dict.fromkeys(keep))
        text = re.sub(r"[ \t]+([.,;:!?])", r"\1", _MARKER.sub(fix, raw)).strip()
        clean = _LIST_PREFIX.sub("", _MARKER.sub("", text)).strip()
        words = _content(clean)
        has_digits = bool(_DIGITS.search(clean))
        if not ms:
            if not has_digits and len(words) < FILLER_MAX_WORDS:
                return Verdict(text, True, False, "connective")
            # An unmarked claim: keep only if one passage clearly supports it.
            best_n, best = 0, 0.0
            for n in range(1, k + 1):
                sc = self._support(clean, n)
                if sc > best:
                    best_n, best = n, sc
            if best_n and best >= UNMARKED_SUPPORT and numbers_ok(clean, [self.passages[best_n - 1]]):
                return Verdict(_attach(text, best_n), True, True, "auto-cited", best)
            return Verdict(text, False, False, "uncited claim", best)
        # A bare marker ("[2]", "1 [1]") says nothing: drop it, so a model that
        # only emits citations falls back to the built-in engine.
        if not words and not re.search(r"[^\W\d_]", clean):
            return Verdict(text, False, True, "no content")
        # "Here is what I found: <claim> [1]." - score the claim, not the lead-in.
        head, sep, tail = clean.partition(": ")
        if sep and tail and len(_content(head)) < FILLER_MAX_WORDS and not _DIGITS.search(head):
            clean = tail
        ok, how, best = self._supported(clean, ms)
        if ok:
            return Verdict(text, True, True, how, best)
        # Small models often cite the neighbouring passage. If another
        # provided passage fully supports the sentence, cite that one instead.
        for n in range(1, k + 1):
            if n in ms:
                continue
            ok2, how2, sc2 = self._supported(clean, [n])
            if ok2:
                return Verdict(_attach(_MARKER.sub("", text).replace(" .", "."), n), True, True,
                               "re-cited ({})".format(how2), sc2)
        return Verdict(text, False, True, how, best)

    def _supported(self, clean: str, ms: List[int]):
        """(supported?, reason, score) of ``clean`` against passages ``ms``."""
        if not numbers_ok(clean, [self.passages[n - 1] for n in ms]):
            return False, "number not in the cited passage", 0.0
        best = max(self._support(clean, n) for n in ms)
        if best >= self.floor:
            return True, "supported", best
        if self.semantic:
            mean = max(self.meaning(clean, n) for n in ms)
            if mean >= self.meaning_support:
                return True, "supported by meaning", mean
            best = max(best, mean)
        return False, "not supported by the cited passage", best

    def run(self, text: str) -> GroundingReport:
        rep = GroundingReport()
        for s in split_sentences(text):
            v = self.check(s)
            (rep.kept if v.keep else rep.dropped).append(v)
        _trim_connectives(rep)
        return rep


def _attach(text: str, n: int) -> str:
    m = re.search(r"([.!?])\s*$", text)
    if m:
        return text[:m.start()] + " [{}]".format(n) + text[m.start():]
    return text + " [{}]".format(n)


def _trim_connectives(rep: GroundingReport) -> None:
    """A trailing connective after the last claim ("Let me know if...") or a
    report with no claim at all keeps no connective text."""
    if not any(v.cited for v in rep.kept):
        rep.dropped.extend(rep.kept)
        rep.kept = []
        return
    while rep.kept and not rep.kept[-1].cited:
        rep.dropped.append(rep.kept.pop())


class SentenceStream:
    """Feed model deltas; get verified sentences as soon as each is complete.

    A sentence is complete once the next one has started (so citation markers
    written after the full stop stay with it). Connective sentences are held
    back until a cited sentence follows them, so a reply that turns out to
    have no verifiable claim never shows anything.
    """

    def __init__(self, grounder: Grounder):
        self.g = grounder
        self.buf = ""
        self.pending: List[Verdict] = []
        self.report = GroundingReport()
        self.done = 0

    def _emit(self, v: Verdict) -> Iterator[str]:
        if not v.keep:
            self.report.dropped.append(v)
            return
        if not v.cited:
            self.pending.append(v)
            return
        for p in self.pending + [v]:
            sep = "" if not self.report.kept else ("\n" if _LIST_PREFIX.match(p.text) else " ")
            self.report.kept.append(p)
            yield sep + p.text
        self.pending = []

    def feed(self, delta: str) -> Iterator[str]:
        self.buf += delta
        sents = split_sentences(self.buf)
        # Everything but the last (possibly unfinished) sentence is final.
        while self.done < len(sents) - 1:
            yield from self._emit(self.g.check(sents[self.done]))
            self.done += 1

    def close(self) -> Iterator[str]:
        sents = split_sentences(self.buf)
        while self.done < len(sents):
            yield from self._emit(self.g.check(sents[self.done]))
            self.done += 1
        self.report.dropped.extend(self.pending)
        self.pending = []

    def text(self) -> str:
        return self.report.text()
