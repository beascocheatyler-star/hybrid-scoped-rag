"""Clean the text a PDF text layer gives us, page by page.

Textbook PDFs come out of a text extractor with noise that hurts retrieval and
shows up verbatim in answers and quizzes:

* running headers/footers ("734 Introduction to Probability Models",
  "Markov Chains 403") repeated on every page, plus bare page numbers;
* words hyphenated across a line or page break ("inde-" / "pendent");
* typographic ligatures (U+FB01 "fi") and soft hyphens;
* wrapped lines inside one paragraph.

clean_pages fixes those and returns the cleaned pages plus the section
headings it saw ("6.5 Limiting Probabilities", "Exercises", "Exercise 12") and
the printed page number of each PDF page when the running header/footer
carries one. Deterministic and dependency-free; it runs on the output of pypdf
(or any extractor that returns one string per page).

Header/footer rule: a line near the top or bottom of a page that repeats on
many pages once digits are masked is a running header/footer (the usual
recipe, e.g. https://github.com/pymupdf/PyMuPDF/discussions/1930).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\ufb05": "st", "\ufb06": "st", "\u00ad": "", "\u2010": "-", "\u2011": "-",
}
_LIG_RE = re.compile("|".join(map(re.escape, LIGATURES)))

EDGE_LINES = 2          # lines at the top and at the bottom of a page checked
MIN_REPEAT_PAGES = 3    # a header must repeat on at least this many pages...
MIN_REPEAT_SHARE = 0.2  # ...and on this share of pages

_PAGE_NO = re.compile(r"^\s*(?:page\s+)?\(?([0-9]{1,4}|[ivxlcdm]{1,6})\)?\s*$", re.I)
# "6.5 Limiting Probabilities", "6.5. Limiting Probabilities", "11.2.1 The ..."
_SECTION = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,2})\.?\s+([A-Z][A-Za-z0-9 ,:;'()\-\u2019&]{2,80})\s*$")
_CHAPTER = re.compile(r"^\s*(?:chapter|ch\.)\s+(\d{1,2})\b[.:]?\s*(.{0,80})$", re.I)
_EXERCISES = re.compile(r"^\s*(exercises|problems|review problems|self-test problems(?: and exercises)?)\s*$", re.I)
_EXERCISE_ITEM = re.compile(r"^\s*(\d{1,3})\.\s+\S")
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or",
                "the", "to", "with", "its", "is", "vs", "via"}


def fix_ligatures(text: str) -> str:
    return _LIG_RE.sub(lambda m: LIGATURES[m.group(0)], text)


def _mask(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def looks_like_title(title: str) -> bool:
    """Heading text: a few words, mostly capitalised, no sentence ending, no math."""
    t = title.strip()
    words = t.split()
    if not (1 <= len(words) <= 10) or t.endswith((".", ",", ";", ":")):
        return False
    if re.search(r"[=<>{}\[\]|^_\\]", t):
        return False
    alpha = [w for w in words if re.match(r"[A-Za-z]", w)]
    if not alpha:
        return False
    caps = sum(1 for w in alpha if w[0].isupper() or w.lower() in _SMALL_WORDS)
    return caps / len(alpha) >= 0.6


def _heading(line: str) -> Optional[Tuple[int, str]]:
    m = _SECTION.match(line)
    if m and looks_like_title(m.group(2)):
        num = m.group(1)
        return num.count(".") + 1, "{} {}".format(num, m.group(2).strip())
    m = _CHAPTER.match(line)
    if m and (not m.group(2).strip() or looks_like_title(m.group(2))):
        rest = m.group(2).strip()
        return 1, "Chapter {}{}".format(m.group(1), (" " + rest) if rest else "")
    m = _EXERCISES.match(line)
    if m:
        return 2, m.group(1).strip().title()
    return None


def _printed_number(line: str) -> Optional[int]:
    """The page number in a running header/footer line, if any."""
    s = line.strip()
    m = _PAGE_NO.match(s)
    if m and m.group(1).isdigit():
        return int(m.group(1))
    m = re.match(r"^(\d{1,4})\s+\D", s) or re.search(r"\D\s+(\d{1,4})$", s)
    return int(m.group(1)) if m else None


def _join_lines(lines: List[str]) -> str:
    """Re-flow wrapped lines: de-hyphenate 'inde-' + 'pendent', join a line that
    continues a sentence with a space, keep blank lines as paragraph breaks."""
    out: List[str] = []
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            if out and out[-1] != "":
                out.append("")
            continue
        if out and out[-1] != "" and not line.startswith("\x00"):
            prev = out[-1]
            if not prev.startswith("\x00H"):
                if re.search(r"[a-z]-$", prev) and re.match(r"\s*[a-z]", line):
                    out[-1] = prev[:-1] + line.lstrip()
                    continue
                if not re.search(r"[.!?:]\s*$", prev) and re.match(r"\s*[a-z(]", line):
                    out[-1] = prev + " " + line.strip()
                    continue
        out.append(line.strip())
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out)


def clean_pages(pages: List[Tuple[int, str]]):
    """Return (pages, headings, printed): pages is [(page_no, text)], headings
    is [(page_no, char_offset_in_that_page_text, level, title)] and printed maps
    PDF page number -> printed page number (from running headers/footers)."""
    split = [(n, fix_ligatures(t).replace("\r", "").split("\n")) for n, t in pages]
    counts: Counter = Counter()
    for _, lines in split:
        body = [ln for ln in lines if ln.strip()]
        counts.update(set(_mask(ln) for ln in body[:EDGE_LINES] + body[-EDGE_LINES:]))
    need = max(MIN_REPEAT_PAGES, int(MIN_REPEAT_SHARE * len(split) + 0.999))
    # Running headers are short; a long repeated line is body text.
    repeated = {k for k, c in counts.items() if c >= need and k.strip("# ") and len(k) <= 80}

    cleaned: List[Tuple[int, List[str]]] = []
    printed: Dict[int, int] = {}
    for n, lines in split:
        body_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        edge = set(body_idx[:EDGE_LINES] + body_idx[-EDGE_LINES:])
        keep: List[str] = []
        for i, ln in enumerate(lines):
            if i in edge and (_mask(ln) in repeated or _PAGE_NO.match(ln)):
                num = _printed_number(ln)
                if num is not None and n not in printed:
                    printed[n] = num
                continue
            keep.append(ln)
        cleaned.append((n, keep))

    # A word hyphenated across a page break: move its first half to the next page.
    for k in range(len(cleaned) - 1):
        lines = cleaned[k][1]
        while lines and not lines[-1].strip():
            lines.pop()
        nxt = cleaned[k + 1][1]
        first = next((j for j, ln in enumerate(nxt) if ln.strip()), None)
        if not lines or first is None:
            continue
        m = re.search(r"(\S*[a-z])-$", lines[-1].rstrip())
        if m and re.match(r"\s*[a-z]", nxt[first]):
            lines[-1] = lines[-1].rstrip()[: m.start(1)].rstrip()
            if not lines[-1]:
                lines.pop()
            nxt[first] = m.group(1) + nxt[first].lstrip()

    out_pages: List[Tuple[int, str]] = []
    headings: List[Tuple[int, int, int, str]] = []
    in_ex = False
    chapter: Optional[int] = None
    for n, lines in cleaned:
        marked: List[str] = []
        for ln in lines:
            h = _heading(ln) if ln.strip() else None
            if h is not None:
                level, title = h
                low = title.lower()
                sm = re.match(r"(\d{1,2})\.", title)
                if sm:
                    chapter = int(sm.group(1))
                elif low.startswith("chapter "):
                    chapter = int(title.split()[1])
                elif _EXERCISES.match(title) and chapter is not None:
                    title = "{} (Chapter {})".format(title, chapter)
                in_ex = bool(_EXERCISES.match(low.split(" (chapter")[0]))
                if marked and marked[-1] != "":
                    marked.append("")
                marked.append("\x00H{}\x00{}\x00{}".format(level, title, ln.strip()))
                marked.append("")
                continue
            em = _EXERCISE_ITEM.match(ln) if in_ex else None
            if em:
                if marked and marked[-1] != "":
                    marked.append("")
                marked.append("\x00E{}\x00".format(em.group(1)) + ln.strip())
                continue
            marked.append(ln)
        text = _join_lines(marked)
        final_lines: List[str] = []
        pos = 0
        for line in text.split("\n"):
            m = re.match(r"\x00H(\d)\x00([^\x00]*)\x00(.*)$", line)
            if m:
                headings.append((n, pos, int(m.group(1)), m.group(2)))
                line = m.group(3)
            m = re.match(r"\x00E(\d+)\x00(.*)$", line)
            if m:
                headings.append((n, pos, 3, "Exercise {}".format(m.group(1))))
                line = m.group(2)
            final_lines.append(line)
            pos += len(line) + 1
        out_pages.append((n, "\n".join(final_lines)))
    return out_pages, headings, printed
