"""A small, bundled English lexicon: a light stemmer, irregular inflections and
a hand-written synonym table. Written for this project (no third-party word
list, no download). Shared by the local answer engine and the built-in
meaning model, so "taught"/"teach" or "worn"/"wear" match everywhere.
"""

from __future__ import annotations

import re
from typing import Dict, FrozenSet

_DOUBLE = re.compile(r"([bdfglmnprt])\1$")

# Irregular forms the suffix rules cannot reach. Ambiguous words ("left",
# "lay", "saw") are deliberately absent.
IRREGULAR: Dict[str, str] = {}
for _line in """
teach taught | buy bought | pay paid | send sent | spend spent | make made | give gave given
take took taken | go went gone | choose chose chosen | write wrote written | hold held
keep kept | lose lost | meet met | tell told | sell sold | bring brought | think thought
find found | build built | begin began begun | break broke broken | child children
man men | woman women | foot feet | tooth teeth | mouse mice | person people | run ran
win won | grow grew grown | know knew known | fall fell fallen | fly flew flown
draw drew drawn | show shown | wear wore worn | eat ate eaten | die died dying | get got gotten
do did done | see seen | speak spoke spoken | steal stole stolen | drive drove driven
ride rode ridden | rise rose risen | forget forgot forgotten | freeze froze frozen
""".replace("\n", " | ").split("|"):
    _forms = _line.split()
    for _f in _forms[1:]:
        IRREGULAR[_f] = _forms[0]


def stem(t: str) -> str:
    """A tiny deterministic English stemmer ("cancelled"/"cancel",
    "prices"/"price", "shipping"/"shipped", "worn"/"wear"). Non-ASCII words
    pass through unchanged."""
    if t.endswith("'s") or t.endswith("\u2019s"):
        t = t[:-2]
    t = t.strip("'\u2019-_")
    if t in IRREGULAR:
        return IRREGULAR[t]
    if not t.isascii() or len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("es") and len(t) > 4 and t[-3] in "sxz":
        t = t[:-2]
    elif t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        t = t[:-1]
    if t.endswith("ing") and len(t) > 5:
        t = t[:-3]
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
    t = _DOUBLE.sub(r"\1", t)
    if t.endswith("e") and len(t) > 3:
        t = t[:-1]
    return t


# Words people ask with that documents tend to phrase differently. A synonym
# match counts less than an exact one wherever it is used. Honesty note: some
# groups were added while reading the tuning paraphrase set (eval/datasets/
# retrieval.jsonl); none were written for paraphrase_heldout.jsonl, which is
# why that set is the one to trust.
SYNONYM_GROUPS = [
    "teach teacher instructor professor lecturer",
    "student pupil learner",
    "worth weight weigh percent percentage",
    "cost price fee charge pay",
    "refund money reimburse reimbursement",
    "book textbook material",
    "build compile",
    "cheat cheating plagiarism dishonesty misconduct copy",
    "test exam quiz midterm",
    "ship shipping deliver delivery send postage",
    "parcel package order",
    "broke broken defect defective damaged faulty",
    "abroad foreign international overseas",
    "money currency coin",
    "change amend amendment modify alter",
    "betray treason",
    "fail failing",
    "late overdue tardy",
    "penalty penalize lose deduct deduction",
    "begin start commence",
    "end finish conclude",
    "buy purchase",
    "allow permit permitted allowed",
    "forbid prohibit prohibited ban banned",
    "need require required requirement",
    "help assist assistance support",
    "fix repair",
    "error mistake bug",
    "big large huge",
    "small little tiny",
    "fast quick rapid",
    "shoe footwear boot sneaker",
    "rule policy regulation",
]

SYNONYMS: Dict[str, FrozenSet[str]] = {}
for _g in SYNONYM_GROUPS:
    _words = [stem(w) for w in _g.split()]
    for _w in _words:
        SYNONYMS[_w] = frozenset(SYNONYMS.get(_w, frozenset()) | (set(_words) - {_w}))


# Too generic to swap into a search (query expansion in HybridIndex), though
# still fine as a synonym inside an answer sentence: "materials" stands for a
# textbook under a "Required materials" heading, but swapping "textbook" for
# "materials" in a notebook that also holds a chemistry lecture finds the
# wrong passage.
NO_EXPANSION = frozenset({"material"})
