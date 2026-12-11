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
    return [r for r in results if r.url.startswith("https://") or r.url.startswith("http://")]


def compose(results: List[WebResult], doc_names: List[str]) -> str:
    """A friendly, clearly labelled answer built from web results."""
    book = doc_names[0] if len(doc_names) == 1 else "your sources"
    lead = "That one isn't in {}, but here's what I found online.".format(_short(book))
    best = results[0]
    lines = [lead, "", "**From the web, not your sources:**", ""]
    if best.snippet:
        lines.append(best.snippet)
        lines.append("")
    lines.append("Links:")
    for r in results[:3]:
        lines.append("- [{}]({})".format(r.title.replace("[", "(").replace("]", ")"), r.url))
    lines += ["", "Double-check anything from the web against your class material."]
    return "\n".join(lines)


def _short(name: str) -> str:
    name = re.sub(r"\.(pdf|docx?|txt|md|epub|pptx?)$", "", name, flags=re.I)
    name = re.sub(r"\s*--\s*.*$", "", name).strip() or name
    return "*{}*".format(name) if name != "your sources" else name
