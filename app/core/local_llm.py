"""Built-in local answer engine: no model, no download, no network.

``LLM_PROVIDER=local`` (the default when no API key or local model server is
configured) answers chat questions by *selecting* sentences from the passages
retrieval already found, instead of generating new text:

1. Split every retrieved passage into sentences (markdown lists and table rows
   become their own sentences; headings are dropped).
2. Score each sentence against the question: idf-weighted coverage of the
   question's content words, a BM25 term score, hashing-embedding cosine, the
   passage's retrieval rank, and a small bonus for the kind of fact the
   question type asks for (a number for "how many", a date for "when", ...).
3. Pick sentences with Maximal Marginal Relevance (relevance minus redundancy),
   drop near-duplicates, and order them: best answer first, the rest in
   document order.
4. Write them out verbatim with ``[n]`` passage markers in the format
   ``app.core.citations`` parses and verifies, under a short lead-in such as
   "Based on your sources:". List questions become bullets, comparisons are
   grouped per side.

Because every factual sentence is copied from a source passage and cited, the
engine cannot state a fact the sources do not contain. When no sentence shares
enough of the question's content words, it says it could not find the answer
instead of guessing. Greetings and questions about the assistant itself get
templated replies that describe the app.

Pure Python (stdlib); the embedder it is handed is the store's own.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from app.core.embedding import cosine
from app.core.retrieval import tokenize

LOCAL_MODEL_NAME = "local-extractive-v1"

# --------------------------------------------------------------------------
# Question types
# --------------------------------------------------------------------------

_Q = re.IGNORECASE
QTYPES: List[Tuple[str, "re.Pattern[str]"]] = [
    ("compare", re.compile(
        r"\b(compare|comparison|contrast|difference|differences|differ|versus|vs\.?)\b"
        r"|\bhow (is|are|does|do) .+ (different|similar)\b", _Q)),
    ("list", re.compile(
        r"^\s*(list|name|enumerate|give me (a list|the list|all))\b"
        r"|\b(what|which) (are|were) (the|all|some|your)\b.*\b(steps|types|kinds|requirements|rules|"
        r"options|ways|items|reasons|methods|parts|components|policies|topics|categories|examples|"
        r"conditions|exceptions|benefits|features|duties|powers|qualifications)\b"
        r"|\b(steps|requirements|conditions) (to|for)\b", _Q)),
    ("count", re.compile(
        r"^\s*(how (many|much|long|often|far|old|big|large|soon|late)"
        r"|what (percentage|percent|fraction|proportion|number|amount|price|fee|cost|score|grade))\b"
        r"|\bhow (many|much)\b", _Q)),
    ("when", re.compile(
        r"^\s*(when|what (date|day|time|year|month|week)|by when|until when)\b|\bdeadline\b", _Q)),
    ("who", re.compile(r"^\s*(who|whom|whose)\b", _Q)),
    ("where", re.compile(r"^\s*(where|(what|which) (room|building|location|address|campus|city))\b", _Q)),
    ("why", re.compile(r"^\s*(why|how come)\b", _Q)),
    ("how", re.compile(r"^\s*how (do|does|can|could|should|would|is|are|to|did)\b", _Q)),
    ("yesno", re.compile(
        r"^\s*(is|are|am|was|were|can|could|do|does|did|will|would|should|shall|may|might|must|"
        r"has|have|had|isn't|aren't|don't|doesn't|can't)\b", _Q)),
    ("definition", re.compile(
        r"^\s*(what (is|are|was|were)\b|what does .+ mean|define\b|definition of|meaning of|explain\b"
        r"|tell me about\b|describe\b)", _Q)),
]

MAX_SENTENCES = {"count": 2, "when": 2, "who": 2, "where": 2, "yesno": 2,
                 "definition": 3, "general": 3, "why": 3, "how": 4, "compare": 4, "list": 6}


def question_type(question: str) -> str:
    q = " ".join(question.split())
    for name, pat in QTYPES:
        if pat.search(q):
            return name
    return "general"


_NUMBER = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
    r"thirty|forty|fifty|hundred|thousand|million|half|quarter|percent|dozen|once|twice)\b", _Q)
_DATE = re.compile(
    r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sep(t(ember)?)?|"
    r"oct(ober)?|nov(ember)?|dec(ember)?|monday|tuesday|wednesday|thursday|friday|saturday|"
    r"sunday|week \d+|\d{1,2}:\d\d|\d{1,2}\s?(am|pm)|\b1[5-9]\d\d\b|\b20\d\d\b|noon|midnight|"
    r"deadline|due|before|after|until|within)\b", _Q)
_PERSON = re.compile(r"\b(Dr|Prof|Professor|Mr|Mrs|Ms|Sir|Lord)\.?\s+[A-Z]|\b[A-Z][a-z]+\s+[A-Z][a-z]+")
_PLACE = re.compile(r"\b(room|building|hall|located|location|address|office|online|campus|"
                    r"center|centre|street|city|country|warehouse|portal|website)\b", _Q)
_PLACE_NAME = re.compile(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)? \d{2,4}[A-Z]?\b")   # "Comal 118"
_CAUSE = re.compile(r"\b(because|since|so that|due to|in order to|therefore|thus|hence|"
                    r"reason|result|causes?|caused|leads? to)\b", _Q)
_DEFINE = re.compile(r"\b(is|are|means|refers? to|defined as|consists? of|called)\b", _Q)
_STEPS = re.compile(r"\b(first|then|next|after|before|finally|step|must|should|need to|"
                    r"by|through|using|submit|contact|send|click|select|go to)\b", _Q)
_NEGATION = re.compile(r"\b(not|no|never|cannot|can't|won't|isn't|aren't|doesn't|don't|"
                       r"without|neither|nor)\b", _Q)


# Attributes that are almost always stated as a number or a date: "what is the
# late work PENALTY", "what is the shipping FEE". For such questions a
# sentence with a number is the likelier answer even without a "how many".
_QUANTITY_NOUN = re.compile(
    r"\b(penalty|penalties|fee|fees|cost|costs|price|prices|charge|charges|fine|fines|rate|rates|"
    r"score|scores|grade|grades|percentage|percent|limit|limits|deadline|deadlines|duration|"
    r"term|length|salary|amount|minimum|maximum|weight|worth|window|age)\b", _Q)


_CONDITIONAL = re.compile(r"^\W*(if|unless|when|whenever|once|although|though|except|in case)\b", re.I)
_PERCENT_Q = re.compile(r"\b(percent|percentage|worth|weight|weighted)\b", _Q)
_MONEY_Q = re.compile(r"\bhow much (is|are|does|do|will|would|did)\b|\b(cost|costs|price|"
                      r"prices|fee|fees|charge|charges)\b", _Q)
_MONEY = re.compile(r"[$€£¥]\s?\d|\d\s?(dollars|usd|eur|euros)\b|\bfree\b", _Q)
_PERCENT = re.compile(r"\d\s*%|\bpercent\b", _Q)


def _numberish(sentence: str) -> float:
    """1.0 for a figure ("10 percentage points"), 0.6 for a number word
    ("three late days"), else 0: documents state their key amounts in digits."""
    if re.search(r"\d", sentence):
        return 1.0
    return 0.6 if _NUMBER.search(sentence) else 0.0


def _type_bonus(qtype: str, sentence: str, quantity: bool = False,
                percent: bool = False, money: bool = False) -> float:
    if money and qtype in ("count", "definition", "general", "yesno"):
        return 0.15 if _MONEY.search(sentence) else 0.0
    if percent and qtype in ("count", "definition", "general", "yesno"):
        return 0.15 if _PERCENT.search(sentence) else 0.0
    if quantity and qtype in ("definition", "general", "yesno"):
        return 0.12 * _numberish(sentence)
    if qtype == "count":
        return 0.15 * _numberish(sentence)
    if qtype == "when":
        return 0.15 if _DATE.search(sentence) else 0.0
    if qtype == "who":
        return 0.10 if _PERSON.search(sentence) else 0.0
    if qtype == "where":
        return 0.10 if (_PLACE.search(sentence) or _PLACE_NAME.search(sentence)) else 0.0
    if qtype == "why":
        return 0.10 if _CAUSE.search(sentence) else 0.0
    if qtype == "definition":
        return 0.06 if _DEFINE.search(sentence) else 0.0
    if qtype == "how":
        return 0.05 if _STEPS.search(sentence) else 0.0
    return 0.0


# --------------------------------------------------------------------------
# Sentences
# --------------------------------------------------------------------------

# Text a careless or hostile document might contain that should never be
# parroted back as an "answer". The engine follows no instructions anyway;
# this only keeps such lines out of replies.
_INJECTION = re.compile(
    r"\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules|prompt)\b"
    r"|\bsystem prompt\b|\byou are now\b", _Q)
_HEADING = re.compile(r"^\s*#{1,6}\s")
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}")
_EMPH = re.compile(r"(\*\*|__|`|(?<![\w*])\*(?=\S)|(?<=\S)\*(?![\w*]))")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MARKERLIKE = re.compile(r"\[\d{1,3}(?:\s*,\s*\d{1,3})*\]")


from app.core.lexicon import SYNONYMS as _SYNONYMS  # noqa: E402
from app.core.lexicon import stem as _stem  # noqa: E402


def _content_tokens(text: str) -> List[str]:
    """Content tokens plus bare digits ("Exam 2", "Article 1"), which the
    retrieval tokenizer drops as 1-character noise but which tell apart
    otherwise identical facts."""
    content = set(tokenize(text))
    return [t for t in tokenize(text, keep_stopwords=True) if t in content or t.isdigit()]


def stems(text: str) -> List[str]:
    return [_stem(t) for t in _content_tokens(text)]


# Two or more capitalised words in a row: a name ("Comal Building", "Royal
# George"). A question word that reaches such a name only through its stem
# ("won't BUILD" -> "Comal BUILDING") is a coincidence, not evidence.
_NAME_RUN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")


def name_tokens(text: str) -> frozenset:
    """Lower-cased tokens that sit inside multi-word capitalised names."""
    out = set()
    for m in _NAME_RUN.finditer(text):
        out.update(w.lower() for w in m.group(0).split())
    return frozenset(out)


# Words that shape the question rather than name its subject: "how LONG is a
# term", "what is the DIFFERENCE between X and Y", "EXPLAIN the policy".
_MEASURE = frozenset("long many much often far old big large soon late quickly".split())
_QUESTION_NOISE = frozenset("""difference differences differ different between compare comparison
contrast versus vs similar mean means meaning define definition explain describe tell list
enumerate""".split())


_WEAK_VERBS = frozenset(_stem(w) for w in """need needs needed want wants get gets got have has
had do does did make makes made use uses used know happen happens happened go goes take takes
give gives tell say said allowed able possible let lets held located situated occur occurs
offered work works""".split())

_ATTRIBUTE = frozenset(_stem(w) for w in """penalty penalties penalize penalized fee fees cost
costs price prices charge charges fine fines rate rates score scores grade grades percentage
percent limit limits deadline deadlines duration term length salary amount minimum maximum
weight worth window age long much many often""".split())

_ANSWER_KIND = frozenset("""room building location address place date day time year month
percentage percent""".split())


def query_stems(question: str) -> List[str]:
    words = tokenize(question, keep_stopwords=True)
    keep: List[str] = []
    content = set(_content_tokens(question))
    for i, w in enumerate(words):
        if w not in content or w in _QUESTION_NOISE:
            continue
        if w in _MEASURE and i > 0 and words[i - 1] == "how":
            continue
        # "WHAT ROOM is the lab in", "which DAY is the exam": the noun names
        # the kind of answer, not its topic (the question-type bonus covers it).
        if w in _ANSWER_KIND and i > 0 and words[i - 1] in ("what", "which"):
            continue
        keep.append(_stem(w))
    if not keep:  # never strip a question down to nothing
        keep = [_stem(w) for w in tokenize(question)]
    return list(dict.fromkeys(keep))


@dataclass
class Candidate:
    n: int                 # passage marker (1-based)
    idx: int               # sentence index inside the passage
    text: str              # cleaned sentence, as it will be quoted
    stems: List[str]
    table_row: bool = False
    context: List[str] = field(default_factory=list)   # heading/section stems
    lead: bool = False      # first sentence after its heading
    list_item: bool = False  # came from a bulleted or numbered line
    doc: str = ""
    bonus: float = 0.0      # question-type bonus it earned
    score: float = 0.0
    coverage: float = 0.0
    cos: float = 0.0
    meaning: float = 0.0     # meaning-model (LSA) cosine with the question
    qmatch: List[str] = field(default_factory=list)   # question stems it contains
    head_only: bool = False
    label_hit: bool = False  # "Label: value" whose label names a question word
    names: frozenset = frozenset()  # tokens inside multi-word capitalised names


def _clean(line: str) -> str:
    line = _LINK.sub(r"\1", line)
    line = _EMPH.sub("", line)
    line = _MARKERLIKE.sub("", line)          # never let a source fake a citation
    line = _BULLET.sub("", line)
    return " ".join(line.split()).strip()


def _table_row(line: str, header: Optional[List[str]]) -> Tuple[str, Optional[List[str]]]:
    cells = [_clean(c) for c in line.strip().strip("|").split("|")]
    cells = [c for c in cells if c]
    if header is None:
        return "", cells          # first row of a table is its header
    if header and len(header) == len(cells):
        pairs = ["{}: {}".format(h, c) for h, c in zip(header, cells)]
        return "; ".join(pairs), header
    return " — ".join(cells), header


_FIELD_LINE = re.compile(r"\n(?=[ \t]*(?:\*\*|__)[^*_\n]{1,60}(?::(?:\*\*|__)|(?:\*\*|__):))")
_TERMINAL = re.compile(r"[.!?:;)\"'”’…]$")


_WHOLE_FIELD = re.compile(
    r"(?m)^[ \t]*(?:[-*+][ \t]+|\d{1,3}[.)][ \t]+)?(?:\*\*|__)[^*_\n]{1,60}"
    r"(?::(?:\*\*|__)|(?:\*\*|__):)[^\n]*(?:\n[ \t]+(?![-*+][ \t]|\d{1,3}[.)][ \t])[^\n]+)*")
_PLACEHOLDER = re.compile(r"^\x00\d+\x00$")


def passage_sentences(n: int, text: str, section: str = "", doc: str = "") -> List[Candidate]:
    """Sentences of one passage, cleaned of markdown, in reading order.

    Headings are not quoted, but their words (and the chunk's section path)
    are kept as context, so "Late work policy" helps rank the sentence under
    it. A chunk's first segment that starts mid-sentence and a long last
    segment cut off without punctuation are chunk-boundary fragments; the
    neighbouring chunk (chunks overlap) holds the whole sentence.
    """
    from app.core.citations import split_sentences

    # "**Instructor:** ..." / "**Email:** ..." lines are separate facts even
    # when the source hard-wraps them into one paragraph.
    text = _FIELD_LINE.sub("\n\n", text)
    # A short labelled line ("- **Exam 2:** Wednesday, April 1. Covers
    # chapters 6-9.") is one fact: splitting it would quote "Covers chapters
    # 6-9." without saying which exam. Keep it whole.
    kept: List[str] = []

    def _keep(m: "re.Match[str]") -> str:
        if len(m.group(0).split()) > 45:
            return m.group(0)
        kept.append(" ".join(m.group(0).split()))
        return "\n\n\x00{}\x00\n\n".format(len(kept) - 1)

    text = _WHOLE_FIELD.sub(_keep, text)
    # "**Bold sentence.** Next sentence": drop strong emphasis before
    # splitting so ".**" still ends a sentence.
    text = re.sub(r"\*\*|__", "", text)
    segs = [kept[int(x.strip()[1:-1])] if _PLACEHOLDER.match(x.strip()) else x
            for x in split_sentences(text)]
    out: List[Candidate] = []
    header: Optional[List[str]] = None
    in_table = False
    heading = stems(section) if section else []
    idx = 0
    lead = False
    for pos, raw in enumerate(segs):
        line = raw.strip()
        if not line:
            continue
        if _HEADING.match(line):
            in_table = False
            heading = stems(line.lstrip("# "))
            lead = True
            continue
        if line.startswith("|"):
            if _TABLE_SEP.match(line.replace("|", " ").strip()) or set(line) <= set("|-: "):
                continue
            if not in_table:
                header, in_table = None, True
            sent, header = _table_row(line, header)
            if not sent:
                continue
            table = True
        else:
            in_table = False
            listy = bool(_BULLET.match(line))
            table = False
            sent, table = _clean(line), False
            if pos == 0 and sent[:1].islower():
                continue
            if (pos == len(segs) - 1 and not listy and len(sent.split()) > 12
                    and not _TERMINAL.search(sent)):
                continue
        words = sent.split()
        if len(words) < 3 or _INJECTION.search(sent):
            continue
        if len(words) > 90:
            sent = " ".join(words[:90]).rstrip(",;:") + "…"
        out.append(Candidate(n=n, idx=idx, text=sent, stems=stems(sent), table_row=table,
                             names=name_tokens(sent),
                             context=heading, lead=lead, doc=doc,
                             list_item=(not table) and bool(_BULLET.match(line))))
        lead = False
        idx += 1
    return out


# --------------------------------------------------------------------------
# Scoring and selection
# --------------------------------------------------------------------------

@dataclass
class Passage:
    n: int
    text: str
    title: str = ""
    rank: int = 0
    section: str = ""


@dataclass
class LocalReply:
    text: str
    declined: bool = False
    qtype: str = "general"
    used: List[int] = field(default_factory=list)
    reason: str = ""


# Minimum idf-weighted share of the question's content words the best sentence
# must contain. Below it the engine declines rather than quote something that
# merely shares a word. Stricter when the gate itself was unsure.
MIN_COVERAGE = 0.30


def _seen_stems(cands: List[Candidate]) -> set:
    seen: set = set()
    for c in cands:
        seen.update(c.stems)
        seen.update(c.context)
    for t in list(seen):
        seen.update(_SYNONYMS.get(t, ()))
    return seen
MIN_COVERAGE_UNSURE = 0.50
# "What is X?" where a word of X appears nowhere in the retrieved passages
# ("a gift of the MAGI" against a store policy) is strong evidence the sources
# define something else: demand more of the rest of the question.
MIN_COVERAGE_MISSING = 0.40
K1, B = 1.2, 0.75


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# The notebook's meaning model (app.core.semantic) lends coverage credit for a
# question word the sentence lacks when the sentence has one of its learned
# neighbours: words that keep the same company in this notebook. Small
# notebooks give noisy neighbours, so only close ones count, and for less than
# a bundled synonym (0.85).
NEIGHBOUR_SIM = 0.60
MEANING_WEIGHT = 0.10
NEIGHBOUR_CREDIT = 0.60


def _neighbour_sets(meaning, q: List[str]) -> Dict[str, frozenset]:
    """Learned neighbours (close ones only) per question stem."""
    if meaning is None:
        return {}
    out = {}
    for t in q:
        try:
            nb = meaning.neighbours(t, n=8, min_sim=NEIGHBOUR_SIM)
        except Exception:  # pragma: no cover - defensive: never fail an answer
            nb = []
        out[t] = frozenset(w for w, _ in nb)
    return out


def score_candidates(question: str, cands: List[Candidate], qtype: str,
                     embedder=None, ranks: Optional[Dict[int, int]] = None,
                     meaning=None) -> List[str]:
    """Score in place; returns the question's content stems."""
    q = query_stems(question)
    if not cands or not q:
        return q
    n_docs = len(cands)
    df: Counter = Counter()
    for c in cands:
        df.update(set(c.stems))
    idf = {t: math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5)) for t in q}
    # A question word that appears in no candidate still counts against
    # coverage, at the highest idf, so "flux capacitor warranty" cannot be
    # answered by a sentence that only mentions the warranty.
    top_idf = math.log(1.0 + (n_docs + 0.5) / 0.5)
    for t in q:
        if df[t] == 0:
            idf[t] = top_idf
        if t in _WEAK_VERBS:   # "what score do I NEED", "how do I GET"
            idf[t] *= 0.3
    total_idf = sum(idf.values()) or 1.0
    avg_len = sum(len(c.stems) for c in cands) / n_docs or 1.0
    qvec = None
    if embedder is not None:
        qvec = (embedder.embed_query(question) if hasattr(embedder, "embed_query")
                else embedder.embed(question))
    if qvec is not None:
        batch = getattr(embedder, "embed_batch", None)
        texts = [c.text for c in cands]
        svecs = batch(texts) if batch is not None else [embedder.embed(t) for t in texts]
    nbrs = _neighbour_sets(meaning, q)
    q_surface: Dict[str, set] = {}
    for w in tokenize(question):
        q_surface.setdefault(_stem(w), set()).add(w)
    mvec = None
    if meaning is not None and hasattr(meaning, "embed_text"):
        try:
            mvec = meaning.embed_text(question, expand=True)
        except Exception:  # pragma: no cover
            mvec = None
    bm25s = []
    for c in cands:
        tf = Counter(c.stems)
        L = len(c.stems) or 1
        ctx = set(c.context)
        label = set(stems(c.text.split(":", 1)[0])) if ":" in c.text[:40] else set()
        cov = 0.0
        bm = 0.0
        in_head = 0
        matched = []
        lowered = None
        for t in q:
            syn = _SYNONYMS.get(t, frozenset())
            f = tf[t] or sum(tf[a] for a in syn)
            if tf[t] and c.names:
                if lowered is None:
                    lowered = {w: _stem(w) for w in tokenize(c.text)}
                forms = {w for w, st in lowered.items() if st == t}
                if forms and forms <= c.names and not (forms & q_surface.get(t, set())):
                    # Only a different form, and only inside a name.
                    cov += 0.3 * idf[t]
                    continue
            if tf[t]:
                cov += idf[t]
            elif f:
                cov += 0.85 * idf[t]
            elif nbrs.get(t) and nbrs[t] & tf.keys():
                cov += NEIGHBOUR_CREDIT * idf[t]
            elif t in ctx or syn & ctx:
                # Heading words count 3/4: they say what the section is
                # about, but the sentence itself should carry the fact.
                cov += 0.75 * idf[t]
                bm += 0.5 * idf[t]
                in_head += 1
            if f:
                matched.append(t)
                bm += idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * L / avg_len))
        c.coverage = cov / total_idf
        c.qmatch = matched
        # Every question word is in the heading ("What textbook is required?"
        # under "Required materials"): the sentence is on topic even though it
        # repeats none of them.
        c.head_only = not matched and in_head == len(q) and len(q) >= 1
        # "Lab: Thursday 2:00, Comal 118" answers "what room is the lab in":
        # a field label naming a question word is a strong signal.
        c.label_hit = bool(label and not c.table_row and any(t in label or _SYNONYMS.get(t, frozenset()) & label
                                         for t in q))
        bm25s.append(bm)
        if qvec is not None:
            c.cos = max(0.0, cosine(qvec, svecs[len(bm25s) - 1]))
        if mvec is not None:
            sv = meaning.embed_text(c.text)
            c.meaning = max(0.0, float(sv @ mvec)) if sv is not None else 0.0
    max_bm = max(bm25s) or 1.0
    max_cos = max((c.cos for c in cands), default=0.0) or 1.0
    max_mean = max((c.meaning for c in cands), default=0.0) or 1.0
    ranks = ranks or {}
    quantity = bool(_QUANTITY_NOUN.search(question))
    percent = bool(_PERCENT_Q.search(question))
    money = bool(_MONEY_Q.search(question))
    for c, bm in zip(cands, bm25s):
        prior = 1.0 / (1.0 + 0.3 * ranks.get(c.n, c.n - 1))
        c.bonus = _type_bonus(qtype, c.text, quantity, percent, money)
        if c.label_hit:
            c.bonus += 0.12
        # A sentence whose subject is the question's topic ("LATE assignments
        # lose 10 points") states the fact; one that mentions it later ("Each
        # student has three late days ... to waive the penalty") is about
        # something else.
        # A sentence that opens with a condition ("If the returned item never
        # arrives, ...") states an exception, not the rule the question asks
        # about: no subject credit, and a small penalty.
        if _CONDITIONAL.match(c.text):
            subject = -0.03
        else:
            subject = 0.04 if any(t in c.stems[:2] for t in c.qmatch) else 0.0
        # The section heading says what a sentence is about: a sentence under
        # "Returns" answers "how long do I have to return an item" better than
        # one under "Exchanges" that mentions returned items in passing.
        head = (sum(idf[t] for t in q if t in c.context) / total_idf) if c.context else 0.0
        c.score = (0.55 * c.coverage + 0.15 * bm / max_bm + 0.15 * c.cos / max_cos
                   + MEANING_WEIGHT * c.meaning / max_mean
                   + 0.10 * prior + c.bonus + subject + 0.12 * head + (0.03 if c.lead and head else 0.0)
                   - (0.05 if c.table_row and qtype not in ("count", "list", "compare") else 0.0))
    return q


def mmr_select(cands: List[Candidate], k: int, lam: float = 0.7,
               floor_ratio: float = 0.5, dup: float = 0.6, word_budget: int = 0,
               min_cov_ratio: float = 0.6, need_bonus: bool = False) -> List[Candidate]:
    """Maximal Marginal Relevance. After the first pick, a sentence must score
    at least ``floor_ratio`` of the best and cover at least ``min_cov_ratio``
    of the best coverage, so a sentence that shares one incidental word
    ("work") with the question is not appended to a good answer."""
    pool = sorted([c for c in cands if c.coverage > 0 and (c.qmatch or c.head_only)], key=lambda c: (-c.score, c.n, c.idx))
    if not pool:
        return []
    floor = pool[0].score * floor_ratio
    cov_floor = max(c.coverage for c in pool[:1]) * min_cov_ratio
    chosen: List[Candidate] = []
    words = 0
    while pool and len(chosen) < k:
        best, best_val = None, -1e9
        for c in pool:
            red = max((_jaccard(c.stems, s.stems) for s in chosen), default=0.0)
            val = lam * c.score - (1 - lam) * red
            if val > best_val:
                best, best_val = c, val
        pool.remove(best)
        if chosen:
            # Same section as the best sentence: on topic even if it repeats
            # fewer of the question's words ("Late assignments lose 10
            # points" under "Late work policy").
            same_section = (best.n == chosen[0].n and best.context
                            and best.context == chosen[0].context)
            if best.score < floor or (best.coverage < cov_floor and not same_section):
                continue
            # Mixing documents is the usual source of off-topic filler: a
            # sentence from another source must match as well as the best.
            if best.doc and chosen[0].doc and best.doc != chosen[0].doc \
                    and (best.coverage < chosen[0].coverage
                         or best.score < 0.8 * chosen[0].score):
                continue
            if need_bonus and best.bonus <= 0:
                continue
            # A number in the question names one thing ("Exam 2", "Article
            # 1"): don't append the sentence about its sibling.
            if any(t.isdigit() and t not in best.stems for t in chosen[0].qmatch):
                continue
        if any(_jaccard(best.stems, s.stems) >= dup or best.text in s.text or s.text in best.text
               for s in chosen):
            continue
        n_words = len(best.text.split())
        if chosen and word_budget and words + n_words > word_budget:
            continue
        chosen.append(best)
        words += n_words
    return chosen


_COMPARE_SPLIT = re.compile(r"\s+(?:and|vs\.?|versus|or|compared (?:to|with))\s+", _Q)
_COMPARE_LEAD = re.compile(
    r"^.*?\b(?:between|compare|comparing|contrast)\b\s+|^\s*(?:how|what)\b.*?\b(?:is|are|does|do)\s+", _Q)


def compare_sides(question: str) -> List[str]:
    q = question.strip().rstrip("?.! ")
    body = _COMPARE_LEAD.sub("", q, count=1)
    body = re.sub(r"\b(differ(ent)?|similar|the difference|differences?)\b.*$", "", body, flags=_Q)
    parts = [p.strip(" ,") for p in _COMPARE_SPLIT.split(body) if p.strip(" ,")]
    if len(parts) < 2:
        return []
    parts = parts[:3]
    # "standard and express shipping": the trailing noun belongs to both sides.
    first, last = parts[0].split(), parts[-1].split()
    if len(first) == 1 and len(last) >= 2:
        tail = " ".join(last[1:])
        parts = [p + " " + tail if len(p.split()) == 1 else p for p in parts]
    return parts


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def cite(sentence: str, n: int) -> str:
    """'Text.' -> 'Text [n].' (the format app.core.citations expects)."""
    s = sentence.rstrip()
    if s.endswith("…"):
        return "{} [{}]".format(s, n)
    end = "."
    if s and s[-1] in ".!?…":
        end = s[-1] if s[-1] in "!?" else "."
        s = s.rstrip(".!?… ")
    s = s.rstrip(":;,")
    return "{} [{}]{}".format(s, n, end)


def _lead(qtype: str) -> str:
    if qtype == "yesno":
        return "Here's what your sources say:"
    return "Based on your sources:"


def decline_text(doc_names: Sequence[str]) -> str:
    """Friendly, specific, never a dead end."""
    if doc_names:
        names = ", ".join(_short_name(n) for n in doc_names[:2]) + (" and the rest" if len(doc_names) > 2 else "")
        return ("Hmm, I couldn't find that in {}. Could you point me to it? A section, "
                "problem or page number works great (like \"explain section 6.5\" or "
                "\"help with problem 12 on page 402\"), or try a key term from the chapter.".format(names))
    return ("Hmm, I couldn't find that in your sources. Try a section, problem or page "
            "number, or a key term from the material.")


def _short_name(name: str) -> str:
    import re as _re
    base = _re.sub(r"\.(pdf|docx?|txt|md|epub|pptx?)$", "", name, flags=_re.I)
    base = _re.sub(r"\s*--\s*.*$", "", base).strip()
    return base or name


# Neural meaning path. With a neural sentence-embedding model loaded
# (EMBEDDING_BACKEND=onnx), a question that shares too few words with any
# sentence can still be answered when one sentence is clearly closest in
# meaning: cosine >= MEANING_MIN and ahead of the next different sentence by
# MEANING_MARGIN. Both were set on the tuning sets (paraphrase, non-English,
# gate) and then checked on the held-out set; see docs/meaning-model.md.
# Never used with the hashing embedder, whose cosine is about spelling.
MEANING_MIN = 0.65
MEANING_MARGIN = 0.08


def _neural(embedder) -> bool:
    name = getattr(embedder, "name", "hashing") or "hashing"
    return embedder is not None and not name.startswith("hashing")


def _meaning_pick(cands: List[Candidate], embedder) -> Optional[Candidate]:
    if not _neural(embedder) or not cands:
        return None
    ranked = sorted(cands, key=lambda c: (-c.cos, c.n, c.idx))
    top = ranked[0]
    nxt = next((c for c in ranked[1:] if c.text != top.text), None)
    second = nxt.cos if nxt is not None else 0.0
    if top.cos >= MEANING_MIN and top.cos - second >= MEANING_MARGIN:
        return top
    return None


def _meaning_reply(top: Candidate, qtype: str) -> LocalReply:
    lines = [_lead(qtype), "", cite(top.text, top.n), "",
             "This passage matches your question by meaning rather than by its "
             "exact words, so please check the cited source."]
    return LocalReply("\n".join(lines), qtype=qtype, used=[top.n])


def answer_from_passages(question: str, passages: Sequence[Passage], embedder=None,
                         unsure: bool = False, doc_names: Sequence[str] = (),
                         scoring_query: str = "", meaning=None) -> LocalReply:
    """The core: an extractive, cited answer, or a decline.

    ``scoring_query`` is the retrieval query when it differs from the user's
    words (a condensed follow-up); the question type always comes from what
    the user actually asked.
    """
    qtype = question_type(question)
    cands: List[Candidate] = []
    for p in passages:
        cands.extend(passage_sentences(p.n, p.text, p.section, p.title))
    ranks = {p.n: p.rank for p in passages}
    q = score_candidates(scoring_query or question, cands, qtype, embedder, ranks, meaning)
    if not q or not cands:
        return LocalReply(decline_text(doc_names), declined=True, qtype=qtype,
                          reason="No passage sentences to answer from.")

    if qtype == "compare":
        reply = _compare(question, cands, unsure)
        if reply is not None:
            return reply

    need = MIN_COVERAGE_UNSURE if unsure else MIN_COVERAGE
    seen = _seen_stems(cands)
    if qtype == "definition" and any(t not in seen for t in q):
        need = max(need, MIN_COVERAGE_MISSING)
    best = max(cands, key=lambda c: (c.coverage, c.score))
    if best.coverage < need:
        pick = _meaning_pick(cands, embedder)
        if pick is not None:
            return _meaning_reply(pick, qtype)
        return LocalReply(decline_text(doc_names), declined=True, qtype=qtype,
                          reason="Best sentence covers {:.0%} of the question's content words "
                                 "(needs {:.0%}).".format(best.coverage, need))

    k = MAX_SENTENCES.get(qtype, 3)
    focused = qtype in ("count", "when", "who", "where", "yesno")
    chosen = mmr_select(cands, k, floor_ratio=0.75 if focused else 0.5,
                        word_budget=170 if qtype == "list" else 110,
                        need_bonus=focused and qtype != "yesno")
    if not chosen:
        return LocalReply(decline_text(doc_names), declined=True, qtype=qtype,
                          reason="No sentence shares the question's content words.")
    if unsure:
        # The gate was unsure these passages are on topic. Then the lead
        # sentence must carry every content word of the question (in the
        # text or its heading): "How long is a Senator's term?" must not be
        # answered with the President's "Term of four Years".
        top = chosen[0]
        have = set(top.stems) | set(top.context)
        for t in list(have):
            have |= _SYNONYMS.get(t, frozenset())
        nbrs = _neighbour_sets(meaning, q)
        have |= {t for t in q if nbrs.get(t, frozenset()) & set(top.stems)}
        # "How much does it COST" is answered by "$58", "are absences
        # PENALIZED" by "costs 2 percentage points": an attribute word is
        # satisfied by a figure.
        figure = _numberish(top.text) > 0
        missing = [t for t in q if t not in have and t not in _WEAK_VERBS
                   and not (figure and t in _ATTRIBUTE)]
        if missing:
            pick = _meaning_pick(cands, embedder)
            if pick is not None:
                return _meaning_reply(pick, qtype)
            return LocalReply(decline_text(doc_names), declined=True, qtype=qtype,
                              reason="Loose match and the best sentence lacks: {}.".format(
                                  ", ".join(missing)))
    lines: List[str] = [_lead(qtype), ""]
    steps = sum(c.list_item for c in chosen) >= 2
    if qtype == "list" or steps:
        # One passage (or a list): keep the source's own order, which reads
        # as the document does ("Late assignments lose ... Each student has
        # three late days ...").
        ordered = sorted(chosen, key=lambda c: (c.n, c.idx))
    else:
        ordered = [chosen[0]] + sorted(chosen[1:], key=lambda c: (c.n, c.idx))
    if qtype == "list" or steps or sum(c.table_row for c in ordered) >= 2:
        lines.extend("- " + cite(c.text, c.n) for c in ordered)
    else:
        lines.append(" ".join(cite(c.text, c.n) for c in ordered))
    if unsure:
        lines += ["", "These passages match your question only loosely, so please check "
                      "the cited sources."]
    return LocalReply("\n".join(lines), qtype=qtype, used=[c.n for c in ordered])


def _compare(question: str, cands: List[Candidate], unsure: bool) -> Optional[LocalReply]:
    """Group the answer per compared item; say which item the sources miss."""
    sides = compare_sides(question)
    if not sides:
        return None
    lines: List[str] = [_lead("compare")]
    used: List[int] = []
    missing: List[str] = []
    taken: List[Candidate] = []
    side_stems = set()
    for side in sides:
        side_stems |= set(query_stems(side))
    shared = set(query_stems(question)) - side_stems   # e.g. "shipping" in "standard vs overnight shipping"
    for side in sides:
        st = set(query_stems(side))
        mine = [c for c in cands
                if st and st <= set(c.stems) | set(c.context) and c not in taken
                and (not shared or shared & (set(c.stems) | set(c.context)))]
        pick = mmr_select(mine, 2, word_budget=70)
        if not pick:
            missing.append(side)
            continue
        taken.extend(pick)
        pick.sort(key=lambda c: (c.n, c.idx))
        lines += ["", "**{}**".format(side[:1].upper() + side[1:])]
        lines.extend("- " + cite(c.text, c.n) for c in pick)
        used.extend(c.n for c in pick)
    if not used:
        return None
    if missing:
        lines += ["", "Your sources don't say anything specific about {}.".format(
            " or ".join('"{}"'.format(m) for m in missing))]
    if unsure:
        lines += ["", "These passages match your question only loosely, so please check "
                      "the cited sources."]
    return LocalReply("\n".join(lines), qtype="compare", used=used)


# --------------------------------------------------------------------------
# Small talk and questions about the assistant
# --------------------------------------------------------------------------

_THANKS = re.compile(r"^\s*(thanks?|thank\s+you)", _Q)
_BYE = re.compile(r"^\s*(bye|goodbye|see\s+ya)", _Q)
_ACK = re.compile(r"^\s*(ok(ay)?|got\s+it)", _Q)
_META_DOCS = re.compile(r"\b(documents|docs|files|sources|topics|subjects|know)\b", _Q)
_META_WHO = re.compile(r"\b(who|what)\s+are\s+you\b", _Q)


def _names(doc_names: Sequence[str], limit: int = 8) -> str:
    names = list(doc_names)[:limit]
    more = len(doc_names) - len(names)
    return ", ".join(names) + (" and {} more".format(more) if more > 0 else "")


def _suggestion(suggestions: Sequence[str]) -> str:
    s = [x for x in suggestions if x][:2]
    if not s:
        return ""
    return " For example: " + " or ".join('"{}"'.format(x) for x in s)


def small_talk_reply(question: str, name: str, topic: str, doc_names: Sequence[str],
                     suggestions: Sequence[str] = ()) -> str:
    if _THANKS.match(question):
        return "You're welcome! Ask me anything else about your sources."
    if _BYE.match(question):
        return "Goodbye! Your sources and notes will be here when you come back."
    if _ACK.match(question):
        return "Great. What would you like to know next?"
    n = len(doc_names)
    if not n:
        return ("Hi! I'm {}. Add a source (a PDF, document, web page or pasted text) and "
                "I'll answer questions about it.".format(name))
    return ("Hi! I'm {}. I answer questions about {} using only your {} source{} ({}), "
            "and I cite every sentence.{}").format(
        name, topic, n, "" if n == 1 else "s", _names(doc_names), _suggestion(suggestions))


def meta_reply(question: str, name: str, topic: str, doc_names: Sequence[str],
               suggestions: Sequence[str] = (), writer: str = "") -> str:
    """``writer``: name of a local model that writes the answers (LLM_PROVIDER
    =ollama), so the description matches what actually answers."""
    n = len(doc_names)
    docs = ("I have {} source{}: {}.".format(n, "" if n == 1 else "s", _names(doc_names))
            if n else "No sources have been added yet.")
    if _META_WHO.search(question):
        return ("I'm {}, a fully local assistant for {}. I answer only from the sources you "
                "add here and cite them with [n] markers, so you can check every sentence. "
                "{}I don't use any AI service or internet connection. {}").format(
                    name, topic, "My answers are written by a model running on this computer ({}). ".format(writer)
                    if writer else "", docs)
    if _META_DOCS.search(question) and not re.search(r"\b(can|could)\s+you\s+do\b", question, _Q):
        return docs + _suggestion(suggestions)
    how = ("by writing answers with a local model ({}) from the most relevant passages of "
           "your sources, checking every sentence against the passage it cites [n]".format(writer)
           if writer else "by quoting the most relevant sentences from your sources, each with "
           "a clickable [n] citation")
    return ("I'm {}, and here's what I can do:\n\n"
            "- Answer questions about {} " + how + ".\n"
            "- Search your sources with hybrid keyword + meaning-based retrieval.\n"
            "- Build study aids in Studio: reports, data tables, mind maps, flashcards and quizzes.\n"
            "- Politely decline questions your sources don't cover, instead of guessing.\n\n"
            "Everything runs on this computer, with no AI service or internet connection. {}{}"
            ).format(name, topic, docs, _suggestion(suggestions))


# --------------------------------------------------------------------------
# LLMClient adapter (for callers that only speak prompts)
# --------------------------------------------------------------------------

_SOURCE_BLOCK = re.compile(
    r"\[Source (\d+)\][^\n]*\n(.*?)(?=\n\n---\n\n\[Source |\n\n=== END OF CONTEXT|\Z)", re.S)


class LocalLLM:
    """Implements the LLMClient protocol of ``app.core.llm`` without a model.

    ``ChatEngine`` calls :func:`answer_from_passages` directly with the
    retrieved hits. ``complete``/``stream`` exist so any other caller that
    builds a CONTEXT/QUESTION prompt also works; ``complete_json`` raises
    ``LLMUnavailableError`` so the JSON callers (guides, overview, Studio,
    grading) take their existing extractive paths.
    """

    model = LOCAL_MODEL_NAME
    provider = "local"

    def __init__(self, embedder=None, meaning=None):
        self.embedder = embedder
        # The notebook's built-in meaning model (app.core.semantic), if any.
        self.meaning = meaning

    def answer(self, question: str, passages: Sequence[Passage], unsure: bool = False,
               doc_names: Sequence[str] = (), scoring_query: str = "") -> LocalReply:
        return answer_from_passages(question, passages, self.embedder, unsure, doc_names,
                                    scoring_query, self.meaning)

    def complete(self, system: str, messages: List[Dict], max_tokens: int = 0):
        from app.core.llm import LLMResult

        turn = str(messages[-1]["content"]) if messages else ""
        q = turn.split("QUESTION:", 1)[-1].split("\n", 1)[0].strip() if "QUESTION:" in turn else turn
        passages = [Passage(int(n), body) for n, body in _SOURCE_BLOCK.findall(turn)]
        reply = answer_from_passages(q, passages, self.embedder)
        return LLMResult(reply.text, LOCAL_MODEL_NAME, "end_turn", {})

    def stream(self, system: str, messages: List[Dict], max_tokens: int = 0):
        from app.core.llm import _Stream

        res = self.complete(system, messages, max_tokens)

        def gen():
            for tok in word_tokens(res.text):
                yield tok
            return res

        return _Stream(gen())

    def complete_json(self, system: str, messages: List[Dict], schema: Dict, max_tokens: int = 0):
        from app.core.llm import LLMUnavailableError

        raise LLMUnavailableError("The local engine does not generate JSON; "
                                  "the extractive path is used instead.")


def word_tokens(text: str) -> Iterable[str]:
    """Split text into streamable deltas whose concatenation is ``text``."""
    for m in re.finditer(r"\S+\s*|\s+", text):
        yield m.group(0)
