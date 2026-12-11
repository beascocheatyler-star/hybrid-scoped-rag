"""Web fallback: when the user's sources do not cover a question, look it up
on the open web without an API key, and say clearly that the answer came from
the web, not from their sources.

Backends, tried in order, all keyless:
  * SearxNG, if SEARXNG_URL points at an instance (self-hosted, private);
    https://docs.searxng.org/dev/search_api.html
  * Wikipedia's search + page-summary APIs (stable JSON, no key):
    https://www.mediawiki.org/wiki/API:Search ,
    https://en.wikipedia.org/api/rest_v1/#/Page%20content/get_page_summary__title_
  * DuckDuckGo's Instant Answer API (no key): https://api.duckduckgo.com/
DuckDuckGo's HTML results page is not used: it answers scripted requests
with a bot check (HTTP 202) and its terms do not allow scraping.

Only the cleaned question is sent (no document text, no chat history).
Turn it off with WEB_FALLBACK=off.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

USER_AGENT = "hybrid-scoped-rag/1.0 (local study assistant; https://github.com/beascocheatyler-star/hybrid-scoped-rag)"
TIMEOUT = 6.0


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


Fetch = Callable[[str], Optional[str]]


def _fetch(url: str) -> Optional[str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:  # nosec - fixed https hosts
            if resp.status != 200:
                return None
            return resp.read(400_000).decode("utf-8", "replace")
    except Exception as exc:
        logger.info("web fallback fetch failed: %s", exc)
        return None


def _strip_html(s: str) -> str:
    import html
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", s or "")).split())


def _first_sentences(text: str, n: int = 3, limit: int = 600) -> str:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join((text or "").split()))
    out = " ".join(parts[:n])
    return out if len(out) <= limit else out[:limit].rsplit(" ", 1)[0] + "..."


def searxng(query: str, base: str, fetch: Fetch) -> List[WebResult]:
    url = base.rstrip("/") + "/search?" + urllib.parse.urlencode({"q": query, "format": "json"})
    body = fetch(url)
    if not body:
        return []
    try:
        data = json.loads(body)
    except ValueError:
        return []
    return [WebResult(_strip_html(r.get("title", "")), r.get("url", ""), _first_sentences(_strip_html(r.get("content", ""))))
            for r in (data.get("results") or [])[:4] if r.get("url", "").startswith("http")]


def wikipedia(query: str, fetch: Fetch, lang: str = "en") -> List[WebResult]:
    host = "https://{}.wikipedia.org".format(lang)
    body = fetch(host + "/w/api.php?" + urllib.parse.urlencode(
        {"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": 3}))
    if not body:
        return []
    try:
        hits = json.loads(body).get("query", {}).get("search", [])
    except ValueError:
        return []
    out: List[WebResult] = []
    for h in hits[:3]:
        title = h.get("title", "")
        if not title:
            continue
        page = host + "/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        snippet = _strip_html(h.get("snippet", ""))
        if not out:  # a real summary for the best match
            s = fetch(host + "/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_")))
            try:
                extract = json.loads(s).get("extract", "") if s else ""
            except ValueError:
                extract = ""
            snippet = _first_sentences(extract) or snippet
        out.append(WebResult(title, page, snippet))
    return out


def duckduckgo_instant(query: str, fetch: Fetch) -> List[WebResult]:
    body = fetch("https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}))
    if not body:
        return []
    try:
        d = json.loads(body)
    except ValueError:
        return []
    if d.get("AbstractText") and str(d.get("AbstractURL", "")).startswith("http"):
        return [WebResult(d.get("Heading") or query, d["AbstractURL"], _first_sentences(d["AbstractText"]))]
    return []


def search(query: str, fetch: Optional[Fetch] = None, searxng_url: str = "") -> List[WebResult]:
    fetch = fetch or _fetch
    query = " ".join(query.split())[:200]
    if not query:
        return []
    results: List[WebResult] = []
    if searxng_url:
        results = searxng(query, searxng_url, fetch)
    if not results:
        results = wikipedia(query, fetch)
    if not results:
        results = duckduckgo_instant(query, fetch)
    results = [r for r in results if r.url.startswith("https://") or r.url.startswith("http://")]
    return [r for r in results if relevant(query, r.title, r.snippet)]


def compose(results: List[WebResult], doc_names: List[str]) -> str:
    """A friendly, clearly labelled answer built from web results."""
    book = clean_title(doc_names[0]) if len(doc_names) == 1 else ""
    lead = ("That one isn't in *{}*, but here's what I found online.".format(book) if book
            else "That one isn't in your sources, but here's what I found online.")
    return render_fact(Fact("", results[0].snippet, results[:3]), lead)


def clean_title(name: str) -> str:
    """'Paris - Wikipedia', 'WikipediaWikimedia Foundation', 'Ross -- (WeLib.org) 2.pdf'
    -> a short readable name ('' when nothing readable is left)."""
    name = re.sub(r"\.(pdf|docx?|txt|md|epub|pptx?|html?)$", "", name or "", flags=re.I)
    name = re.sub(r"\s*--\s*.*$", "", name)
    name = re.sub(r"(?i)\s+[-|\u2013\u2014:]\s+(wikipedia|wikimedia commons|youtube|medium|reddit|britannica)$", "", name)
    # glued site/publisher names from <title> soup
    name = re.sub(r"(?i)(wikipedia)?wikimedia foundation", "", name)
    name = re.sub(r"(?i)^wikipedia$", "", name.strip())
    return " ".join(name.split()).strip(" -|:")


def _short(name: str) -> str:
    n = clean_title(name)
    return "*{}*".format(n) if n else "your sources"


# --------------------------------------------------------------------------
# Answering general questions: factoids (Wikidata), relevance-checked search
# --------------------------------------------------------------------------

STOP = set("""a an the of in on at to for from by with about and or is are was were be been being
do does did what what's whats who who's whos whom whose which when where why how is it its this that
these those me my i you your please tell show give find can could would will u ur pls plz know
explain define meaning mean called name there here some any much many one""".split())

# "capital of France" -> Wikidata property. https://www.wikidata.org/wiki/Property:P36
FACT_PROPS = [
    (r"\bcapital(?: city)?\b", "P36", "capital"),
    (r"\bpopulation\b|\bhow many people\b", "P1082", "population"),
    (r"\bcurrency\b", "P38", "currency"),
    (r"\b(?:official )?languages?\b", "P37", "official language"),
    (r"\bpresident\b|\bhead of state\b", "P35", "head of state"),
    (r"\bprime minister\b|\bhead of government\b|\bmayor\b", "P6", "head of government"),
    (r"\bcontinent\b", "P30", "continent"),
    (r"\bwhen was .* born\b|\bbirth ?date\b|\bborn\b", "P569", "date of birth"),
    (r"\bwhen did .* die\b|\bdeath\b|\bdied\b", "P570", "date of death"),
    (r"\bwho (?:wrote|is the author)\b|\bauthor\b", "P50", "author"),
    (r"\bceo\b", "P169", "CEO"),
    (r"\bwhen was .* (?:founded|created|established)\b|\bfounded\b", "P571", "founded"),
    (r"\bhighest point\b|\btallest mountain\b", "P610", "highest point"),
    (r"\bhow (?:tall|high) is (?:mount|mt\.?|the mountain)\b|\belevation\b", "P2044", "elevation"),
    (r"\bhow (?:tall|high)\b|\bheight\b", "P2048", "height"),
    (r"\bhow (?:big|large) is\b|\barea\b", "P2046", "area"),
    (r"\bhow long is\b|\blength\b", "P2043", "length"),
]

# Wikidata unit items -> short labels.
UNITS = {"Q11573": "m", "Q828224": "km", "Q712226": "km\u00b2", "Q25343": "m\u00b2", "Q174728": "cm",
         "Q3710": "ft", "Q253276": "mi", "Q232291": "sq mi", "Q81292": "acres", "Q35852": "ha"}


def key_terms(question: str) -> List[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", question)
    return [w for w in words if w.lower() not in STOP and len(w) > 1]


def _entity(question: str, prop_rx: str) -> str:
    """'what's the capital of France?' -> 'France'."""
    q = " ".join(question.strip().rstrip("?.!").split())
    m = re.search(r"\b(?:when|where)\s+(?:was|did|is)\s+(.+?)\s+(?:born|die|died|founded|created|established)\b", q, re.I) \
        or re.search(r"\bwho\s+(?:wrote|is the author of|founded)\s+(.+)$", q, re.I)
    if m:
        return re.sub(r"(?i)^(the|a|an)\s+", "", m.group(1)).strip(" ?.!,'\"")
    m = re.search(r"\bhow\s+(?:tall|high|big|large|long)\s+is\s+(?:the\s+)?(.+)$", q, re.I)
    if m:
        return m.group(1).strip(" ?.!,'\"")
    m = re.search(r"(?:\bof|\bin|\bfor)\s+(?:the\s+)?(.+)$", q, re.I)
    if m:
        ent = m.group(1)
    else:
        ent = re.sub(prop_rx, " ", q, flags=re.I)
        ent = re.sub(r"(?i)\b(when|was|is|did|who|what|the|wrote|born|die|founded|created|established|whats|what's)\b", " ", ent)
    ent = re.sub(r"(?i)\b(the|a|an)\b", " ", ent)
    return " ".join(ent.split()).strip(" ?.!,'\"")


def relevant(question: str, title: str, text: str) -> bool:
    """A result must mention the question's key entity, not just share a word
    ('capital' of France must not match 'Capital punishment')."""
    terms = key_terms(question)
    if not terms:
        return False
    hay = (title + " " + text).lower()
    caps = [t for t in terms if t[0].isupper()] or terms
    hit_caps = sum(1 for t in caps if t.lower() in hay)
    hit_all = sum(1 for t in terms if t.lower() in hay)
    if hit_caps == 0:
        return False
    return hit_all >= max(1, (len(terms) + 1) // 2)


def _wd_value(claim) -> Optional[object]:
    try:
        dv = claim["mainsnak"]["datavalue"]
    except (KeyError, TypeError):
        return None
    v = dv.get("value")
    t = dv.get("type")
    if t == "wikibase-entityid":
        return ("item", v.get("id"))
    if t == "quantity":
        unit = str(v.get("unit", "")).rsplit("/", 1)[-1]
        amount = v.get("amount", "").lstrip("+")
        return ("quantity", amount + ((" " + UNITS[unit]) if unit in UNITS else ""))
    if t == "time":
        return ("time", v.get("time", ""))
    if t == "monolingualtext":
        return ("text", v.get("text"))
    if t == "string":
        return ("text", v)
    return None


def _fmt_time(t: str) -> str:
    m = re.match(r"[+-]?(\d{4})-(\d{2})-(\d{2})", t)
    if not m:
        return t
    y, mo, d = m.groups()
    months = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]
    if mo == "00":
        return str(int(y))
    if d == "00":
        return "{} {}".format(months[int(mo) - 1], int(y))
    return "{} {}, {}".format(months[int(mo) - 1], int(d), int(y))


@dataclass
class Fact:
    answer: str
    sentence: str
    links: List[WebResult]


def wikidata_fact(question: str, fetch: Fetch) -> Optional[Fact]:
    """Factoid answers straight from Wikidata ('capital of France' -> Paris)."""
    prop = None
    for rx, pid, label in FACT_PROPS:
        if re.search(rx, question, re.I):
            prop = (rx, pid, label)
            break
    if prop is None:
        return None
    rx, pid, label = prop
    ent = _entity(question, rx)
    if not ent or len(ent) > 80:
        return None
    api = "https://www.wikidata.org/w/api.php?"
    body = fetch(api + urllib.parse.urlencode({"action": "wbsearchentities", "search": ent,
                                               "language": "en", "format": "json", "limit": 1}))
    try:
        found = (json.loads(body).get("search") or []) if body else []
    except ValueError:
        found = []
    if not found:
        return None
    qid, ename = found[0].get("id"), found[0].get("label") or ent
    # wbgetclaims for one property: a whole entity can be megabytes (France).
    body = fetch(api + urllib.parse.urlencode({"action": "wbgetclaims", "entity": qid, "property": pid,
                                               "format": "json"}))
    try:
        claims_json = json.loads(body) if body else None
    except ValueError:
        claims_json = None
    if not claims_json:
        return None
    body = fetch(api + urllib.parse.urlencode({"action": "wbgetentities", "ids": qid, "props": "sitelinks",
                                               "sitefilter": "enwiki", "format": "json"}))
    try:
        ent_json = json.loads(body)["entities"][qid] if body else {}
    except (ValueError, KeyError):
        ent_json = {}
    ent_json["claims"] = claims_json.get("claims") or {}
    claims = (ent_json.get("claims") or {}).get(pid) or []
    preferred = [c for c in claims if c.get("rank") == "preferred"] or \
        [c for c in claims if c.get("rank") != "deprecated"]
    if not preferred:
        return None
    val = _wd_value(preferred[-1] if pid == "P1082" else preferred[0])
    if val is None:
        return None
    kind, v = val
    links = [WebResult("Wikidata: " + ename, "https://www.wikidata.org/wiki/" + qid, "")]
    wiki_title = ((ent_json.get("sitelinks") or {}).get("enwiki") or {}).get("title")
    if wiki_title:
        links.append(WebResult("Wikipedia: " + wiki_title,
                               "https://en.wikipedia.org/wiki/" + urllib.parse.quote(wiki_title.replace(" ", "_")), ""))
    if kind == "item":
        body = fetch(api + urllib.parse.urlencode({"action": "wbgetentities", "ids": v, "props": "labels|sitelinks",
                                                   "languages": "en", "sitefilter": "enwiki", "format": "json"}))
        try:
            e2 = json.loads(body)["entities"][v] if body else {}
        except (ValueError, KeyError):
            e2 = {}
        name = ((e2.get("labels") or {}).get("en") or {}).get("value")
        if not name:
            return None
        t2 = ((e2.get("sitelinks") or {}).get("enwiki") or {}).get("title")
        if t2:
            links.append(WebResult("Wikipedia: " + t2,
                                   "https://en.wikipedia.org/wiki/" + urllib.parse.quote(t2.replace(" ", "_")), ""))
        answer = name
    elif kind == "quantity":
        num, _, unit = v.partition(" ")
        try:
            f = float(num)
            answer = "{:,}".format(int(f)) if f.is_integer() else "{:,.2f}".format(f).rstrip("0").rstrip(".")
        except ValueError:
            answer = num
        answer = (answer + " " + unit).strip()
        if unit == "m":
            try:
                answer += " ({:,} ft)".format(int(round(float(num) * 3.28084)))
            except ValueError:
                pass
    elif kind == "time":
        answer = _fmt_time(v)
    else:
        answer = str(v)
    sentence = "The {} of {} is **{}**.".format(label, ename, answer)
    if label in ("date of birth",):
        sentence = "{} was born on **{}**.".format(ename, answer)
    elif label == "date of death":
        sentence = "{} died on **{}**.".format(ename, answer)
    elif label == "founded":
        sentence = "{} was founded in **{}**.".format(ename, answer)
    elif label in ("elevation", "height"):
        sentence = "{} is **{}** {}.".format(ename, answer, "high" if label == "elevation" else "tall")
    elif label == "area":
        sentence = "{} covers about **{}**.".format(ename, answer)
    elif label == "length":
        sentence = "{} is about **{}** long.".format(ename, answer)
    elif label == "population":
        sentence = "The population of {} is about **{}** (latest figure on Wikidata).".format(ename, answer)
    return Fact(answer, sentence, links)


def ddg_answer(question: str, fetch: Fetch) -> Optional[Fact]:
    body = fetch("https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {"q": question, "format": "json", "no_html": 1, "skip_disambig": 1}))
    if not body:
        return None
    try:
        d = json.loads(body)
    except ValueError:
        return None
    ans = str(d.get("Answer") or "").strip()
    if ans and not ans.startswith("<"):
        return Fact(ans, ans if ans.endswith(".") else ans + ".",
                    [WebResult("DuckDuckGo", "https://duckduckgo.com/?" + urllib.parse.urlencode({"q": question}), "")])
    text = d.get("AbstractText") or ""
    url = str(d.get("AbstractURL") or "")
    if text and url.startswith("http") and relevant(question, d.get("Heading") or "", text):
        return Fact("", _first_sentences(text, 2), [WebResult(d.get("Heading") or "Source", url, "")])
    return None


def lookup(question: str, fetch: Optional[Fetch] = None, searxng_url: str = "") -> Optional[Fact]:
    """Best web answer for a general question, or None. Order: Wikidata facts,
    DuckDuckGo instant answers, relevance-checked search results."""
    fetch = fetch or _fetch
    q = " ".join(question.split())[:200]
    if not q:
        return None
    for fn in (wikidata_fact, ddg_answer):
        try:
            fact = fn(q, fetch)
        except Exception as exc:  # one backend failing must not stop the rest
            logger.info("web lookup %s failed: %s", fn.__name__, exc)
            fact = None
        if fact is not None:
            return fact
    m = re.match(r"(?i)^\s*(?:what|who)(?:'s|\s+is|\s+are|\s+was|\s+were)\s+(?:an?\s+|the\s+)?(.+?)\s*\??$", q)
    if m and len(m.group(1).split()) <= 6:
        fact = wiki_summary(m.group(1), q, fetch)
        if fact is not None:
            return fact
    results = search(q, fetch=fetch, searxng_url=searxng_url)
    if not results:
        return None
    best = results[0]
    return Fact("", best.snippet, results[:3])


def render_fact(fact: Fact, lead: str = "") -> str:
    lines = []
    if lead:
        lines += [lead, ""]
    lines.append(fact.sentence)
    lines.append("")
    links = " · ".join("[{}]({})".format(l.title.replace("[", "(").replace("]", ")"), l.url)
                       for l in fact.links if l.url.startswith("http"))
    lines.append("_From the web, not your sources._ Sources: {}".format(links or "none"))
    return "\n".join(lines)



def wiki_summary(title: str, question: str, fetch: Fetch) -> Optional[Fact]:
    """'what is a Markov chain' -> the summary of the page with that title."""
    t = title.strip().replace(" ", "_")
    body = fetch("https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(t[:1].upper() + t[1:]))
    try:
        d = json.loads(body) if body else {}
    except ValueError:
        d = {}
    if d.get("type") not in ("standard",) or not d.get("extract"):
        return None
    if not relevant(question, d.get("title", ""), d.get("extract", "")):
        return None
    url = ((d.get("content_urls") or {}).get("desktop") or {}).get("page") or \
        "https://en.wikipedia.org/wiki/" + urllib.parse.quote(t)
    return Fact("", _first_sentences(d["extract"], 2), [WebResult("Wikipedia: " + d.get("title", title), url, "")])
