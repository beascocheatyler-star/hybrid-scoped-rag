"""Answer-quality eval for the local engines on eval/datasets/qa.jsonl.

    python -m eval.answers_local --engine extractive --split dev
    EMBEDDING_BACKEND=onnx RERANKER=onnx python -m eval.answers_local --engine extractive --split heldout
    EMBEDDING_BACKEND=onnx RERANKER=onnx OLLAMA_MODEL=qwen2.5:7b-instruct \\
        python -m eval.answers_local --engine llm --split heldout --gate

qa.jsonl (115 paraphrase, 66 non-English in 8 languages, 34 multi-fact) is
split dev / heldout once, deterministically, before any tuning; thresholds are
set on dev only, held-out is reported blind. ``--gate`` adds gate.jsonl (82
off-topic, 82 answerable questions), split the same way.

Per answer:
  answered     in scope with >= 1 supported citation
  correct      answered, every required fact stated, and a cited passage
               contains the gold span (right fact from the right place)
  facts        every required fact stated (any listed alternative)
  gold_cited   a supported citation's passage contains the gold span
  cit_support  supported citations / citations shown
  unsupported  answer sentences that make a claim the verifier cannot tie to a
               cited passage (uncited factual sentence, weak citation, or a
               number missing from the cited passages) / claim sentences
  dropped      sentences the grounding guard removed before display (LLM only)
  fallback     LLM answers that fell back to the built-in engine
  latency      wall clock per answer on this machine
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.citations import _content  # noqa: E402
from app.core.grounding import numbers_ok  # noqa: E402
from app.core.local_llm import LOCAL_MODEL_NAME, LocalLLM  # noqa: E402
from app.core.metadata import ScopeFilter  # noqa: E402
from app.core.persona import PRESETS  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval import run as R  # noqa: E402


def _words(t: str) -> set:
    return set(re.findall(r"\w+", t.lower()))


def states(answer: str, alts: List[str]) -> bool:
    have = _words(answer)
    low = answer.lower()
    for a in alts:
        w = re.findall(r"\w+", a.lower())
        if (w and all(x in have for x in w)) or (a.strip() and a.lower() in low):
            return True
    return False


def split_of(question: str) -> str:
    return "dev" if int(hashlib.sha1(question.encode()).hexdigest(), 16) % 2 == 0 else "heldout"


def make_client(engine: str):
    if engine == "extractive":
        return LocalLLM()
    from app.core.llm import OllamaLLM
    st = R._settings()
    return OllamaLLM(model=st.ollama_model, host=st.ollama_host, timeout=st.ollama_timeout,
                     num_ctx=st.ollama_num_ctx)


class CachedLLM:
    """Replays model replies recorded by an earlier run (``--cache``).

    The local model runs with temperature 0 and a fixed seed, so for the same
    prompt it writes the same reply. Recording replies lets the grounding
    thresholds be re-tuned on dev without re-running the model; rows served
    from the cache are flagged and left out of the latency figures."""

    def __init__(self, inner, path: str):
        self._inner, self._path = inner, Path(path)
        self._db: Dict[str, Dict] = {}
        if self._path.exists():
            for line in self._path.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    self._db[e["key"]] = e
        self.hits = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _key(self, system, messages, max_tokens) -> str:
        blob = json.dumps([self._inner.name, system, messages, max_tokens], ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def stream(self, system, messages, max_tokens=0):
        from app.core.llm import LLMResult, _Stream
        key = self._key(system, messages, max_tokens)
        if key in self._db:
            self.hits += 1
            e = self._db[key]

            def replay():
                t = e["text"]
                for i in range(0, len(t), 24):
                    yield t[i:i + 24]
                return LLMResult(t, self._inner.name, e.get("stop", "stop"), e.get("usage", {}))
            return _Stream(replay())
        inner = self._inner.stream(system, messages, max_tokens)
        db, path = self._db, self._path

        def record():
            for d in inner:
                yield d
            res = inner.result
            e = {"key": key, "text": res.text, "stop": res.stop_reason, "usage": res.usage}
            db[key] = e
            with path.open("a") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            return res
        return _Stream(record())


def claims(ans, store) -> (int, int):
    """(claim sentences, unsupported claim sentences)."""
    n = bad = 0
    hits = {}
    for c in ans.verified_citations:
        ch = store.index.chunk_at(c["source_id"], c["position"])
        if ch is not None:
            hits[c["marker"]] = ch.text
    for s in ans.sentences:
        text = s["text"]
        is_claim = bool(re.search(r"\d", text)) or len(_content(text)) >= 4
        if not is_claim:
            continue
        n += 1
        if not s["markers"] or not s["supported"]:
            bad += 1
        elif not numbers_ok(text, [hits[m] for m in s["markers"] if m in hits]):
            bad += 1
    return n, bad


def ask(store, client, question, scope=None):
    from app.core.engine import ChatEngine
    eng = ChatEngine(R._settings(), store)
    eng._client = client
    t0 = time.perf_counter()
    ans = eng.answer(question, PRESETS["generic"], scope=scope)
    return ans, time.perf_counter() - t0


def _full(store, h) -> str:
    ch = store.index.chunk_at(h["source_id"], h["position"])
    return ch.text if ch is not None else h["excerpt"]


def answered(ans) -> bool:
    return ans.in_scope and any(not c["weak"] for c in ans.verified_citations)


def gold(ans, store, spans) -> bool:
    for c in ans.verified_citations:
        if c["weak"]:
            continue
        ch = store.index.chunk_at(c["source_id"], c["position"])
        if ch is not None and M.span_in(ch.text, spans):
            return True
    return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["extractive", "llm"], required=True)
    p.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    p.add_argument("--kinds", default="")
    p.add_argument("--limit", type=int, default=0, help="first N rows per kind (quick runs)")
    p.add_argument("--gate", action="store_true", help="also gate.jsonl off-topic/answerable")
    p.add_argument("--out", default="")
    p.add_argument("--cache", default="", help="record/replay model replies (llm engine)")
    a = p.parse_args(argv)

    nbs = R.build_notebooks()
    client = make_client(a.engine)
    if a.cache and a.engine == "llm":
        client = CachedLLM(client, a.cache)
    rows = [r for r in R.load("qa.jsonl") if a.split in ("all", r["split"])]
    if a.kinds:
        rows = [r for r in rows if r["kind"] in a.kinds.split(",")]
    if a.limit:
        seen: Dict[str, int] = {}
        keep = []
        for r in rows:
            seen[r["kind"]] = seen.get(r["kind"], 0) + 1
            if seen[r["kind"]] <= a.limit:
                keep.append(r)
        rows = keep
    per: List[Dict] = []
    for i, r in enumerate(rows, 1):
        store = nbs[r["notebook"]]
        h0 = getattr(client, "hits", 0)
        ans, dt = ask(store, client, r["question"])
        cached = getattr(client, "hits", 0) > h0
        n_claim, n_bad = claims(ans, store)
        rec = {"q": r["question"], "kind": r["kind"], "lang": r["lang"], "nb": r["notebook"],
               "split": r["split"], "answered": answered(ans), "gold": gold(ans, store, r["spans"]),
               "facts": all(states(ans.text, f) for f in r["facts"]),
               "cit": len(ans.verified_citations),
               "cit_ok": sum(1 for c in ans.verified_citations if not c["weak"]),
               "claims": n_claim, "unsupported": n_bad,
               "dropped": int((ans.usage or {}).get("dropped_sentences", 0)),
               "fallback": a.engine == "llm" and ans.model == LOCAL_MODEL_NAME,
               "model": ans.model, "latency": round(dt, 2), "cached": cached, "answer": ans.text, "reason": ans.reason,
               "guard_dropped": getattr(ans, "grounding_dropped", []),
               "raw": getattr(ans, "model_raw", None),
               "decision": str(ans.decision), "passages": [_full(store, h) for h in (ans.retrieval or [])]}
        rec["correct"] = rec["answered"] and rec["facts"] and rec["gold"]
        per.append(rec)
        print("[{}/{}] {:5.1f}s {} {} {}".format(i, len(rows), dt, "OK " if rec["correct"] else
              ("ans" if rec["answered"] else "---"), r["kind"][:5], r["question"][:70]), flush=True)
    gate_rows: List[Dict] = []
    if a.gate:
        for r in R.load("gate.jsonl"):
            sp = split_of(r["question"])
            if a.split not in ("all", sp):
                continue
            scope = ScopeFilter.parse(r["scope"]) if r.get("scope") else None
            store = nbs[r["notebook"]]
            h0 = getattr(client, "hits", 0)
            ans, dt = ask(store, client, r["question"], scope)
            gate_rows.append({"q": r["question"], "expected": r["expected"], "split": sp,
                              "answered": answered(ans), "decision": str(ans.decision),
                              "latency": round(dt, 2), "model": ans.model,
                              "cached": getattr(client, "hits", 0) > h0,
                              "fallback": a.engine == "llm" and ans.model == LOCAL_MODEL_NAME
                              and ans.decision in ("in_scope", "borderline"),
                              "answer": ans.text[:300]})
    res = summarize(per, gate_rows)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": res, "rows": per, "gate": gate_rows},
                                          indent=1, ensure_ascii=False))
    return 0


def summarize(per: List[Dict], gate_rows: List[Dict]) -> Dict:
    def rate(xs, key):
        return round(sum(1 for x in xs if x[key]) / len(xs), 3) if xs else None
    out: Dict = {"n": len(per)}
    for kind in ["all", "paraphrase", "non_english", "multi_fact"]:
        xs = per if kind == "all" else [x for x in per if x["kind"] == kind]
        if not xs:
            continue
        out[kind] = {"n": len(xs), "correct": rate(xs, "correct"), "answered": rate(xs, "answered"),
                     "facts": rate(xs, "facts"), "gold_cited": rate(xs, "gold"),
                     "correct_count": sum(1 for x in xs if x["correct"])}
    cit = sum(x["cit"] for x in per)
    out["citation_support"] = round(sum(x["cit_ok"] for x in per) / cit, 3) if cit else None
    cl = sum(x["claims"] for x in per)
    out["unsupported_claim_rate"] = round(sum(x["unsupported"] for x in per) / cl, 3) if cl else None
    out["dropped_by_guard"] = sum(x["dropped"] for x in per)
    out["fallback_rate"] = rate(per, "fallback")
    lat = sorted(x["latency"] for x in per if not x.get("cached"))
    out["latency_measured_n"] = len(lat)
    if lat:
        out["latency_p50_s"] = round(statistics.median(lat), 2)
        out["latency_p95_s"] = round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2)
    if gate_rows:
        off = [g for g in gate_rows if g["expected"] != "answer"]
        on = [g for g in gate_rows if g["expected"] == "answer"]
        out["off_topic_answered"] = "{}/{}".format(sum(g["answered"] for g in off), len(off))
        out["answerable_declined"] = "{}/{}".format(sum(not g["answered"] for g in on), len(on))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
