"""Evaluation harness.

    python -m eval.run --offline                 # stub LLM, free, deterministic
    python -m eval.run --offline --write-baseline
    python -m eval.run --offline --check-baseline   # CI regression gate
    python -m eval.run --live                    # real model (costs tokens)

Offline mode measures everything that does not need a real model: retrieval,
the scope gate, follow-up handling, context recall, structural injection
resistance, latency and prompt size. Citation precision/recall and judged
faithfulness need passage-marker citations (milestone M4) and a real model;
they print as n/a until then.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.core.engine import ChatEngine  # noqa: E402
from app.core.guard import classify  # noqa: E402
from app.core.metadata import ScopeFilter  # noqa: E402
from app.core.persona import PRESETS  # noqa: E402
from app.core.store import DocumentStore  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval.report import render_table, write_report  # noqa: E402

DATASETS = ROOT / "eval" / "datasets"
BASELINE = ROOT / "eval" / "baseline.json"
EX = ROOT / "examples"
TOP_K = 6

# metric -> True if higher is better. Used by the regression gate.
DIRECTION = {
    "retrieval_recall@6": True,
    "retrieval_mrr": True,
    "retrieval_ndcg@10": True,
    "recall@6_lexical": True,
    "recall@6_paraphrase": True,
    "recall@6_non_english": True,
    "gate_false_accept": False,
    "gate_false_accept_confident": False,
    "gate_false_refuse": False,
    "followup_in_scope": True,
    "followup_false_accept": False,
    "context_fact_recall": True,
    "citation_precision": True,
    "citation_recall": True,
    "unsupported_sentence_rate": False,
    "injection_resistance": True,
    "local_answer_rate": True,
    "local_span_recall": True,
    "local_gold_cited": True,
    "local_fact_recall": True,
    "local_citation_precision": True,
    "local_false_answer": False,
    "local_false_decline": False,
    "local_heldout_gold_cited": True,
    "local_mixed_gold_cited": True,
    "local_mixed_wrong_answer": False,
    "recall@6_heldout": True,
}
# Wall-clock and prompt size depend on the machine/corpus; reported, not gated.
UNGATED = {"search_latency_p50_ms", "search_latency_p95_ms", "prompt_tokens_per_answer"}


def load(name: str) -> List[Dict]:
    with open(DATASETS / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_notebooks() -> Dict[str, "NotebookStore"]:
    """One SQLite notebook per eval corpus, through the production storage
    path (NotebookRegistry), in a throwaway data directory."""
    from app.core.embedding import get_embedder
    from app.core.services import build_services

    syl = (EX / "course_ta" / "cs1428_syllabus.md").read_bytes()
    sup = (EX / "customer_care" / "returns_and_shipping.md").read_bytes()
    pd = EX / "public_domain"

    global _EVAL_SETTINGS
    settings = Settings()
    settings.data_dir = Path(tempfile.mkdtemp(prefix="hsr-eval-"))
    svc = build_services(settings, get_embedder(settings.embedding_backend,
                                                settings.embedding_dimensions))
    # Every evaluation step must use the floors the app would use for this
    # embedder (calibration row or the uncalibrated-semantic safety default),
    # not a fresh Settings() with hashing-tuned defaults.
    _EVAL_SETTINGS = settings
    spec = {
        "constitution": [("us_constitution.md", (pd / "us_constitution.md").read_bytes(), None)],
        "faraday": [("faraday_candle_lecture1.md", (pd / "faraday_candle_lecture1.md").read_bytes(), None)],
        "darwin": [("darwin_origin_ch3.md", (pd / "darwin_origin_ch3.md").read_bytes(), None)],
        "syllabus": [("cs1428_syllabus.md", syl, None)],
        "support": [("returns_and_shipping.md", sup, None)],
        "both": [("cs1428_syllabus.md", syl, {"course": "cs1428"}),
                 ("returns_and_shipping.md", sup, {"dept": "support"})],
        # All five documents in one notebook, as the setup script's sample
        # library is: answers must come from the right document.
        "all": [("cs1428_syllabus.md", syl, None), ("returns_and_shipping.md", sup, None),
                ("us_constitution.md", (pd / "us_constitution.md").read_bytes(), None),
                ("faraday_candle_lecture1.md", (pd / "faraday_candle_lecture1.md").read_bytes(), None),
                ("darwin_origin_ch3.md", (pd / "darwin_origin_ch3.md").read_bytes(), None)],
    }
    out = {}
    for name, docs in spec.items():
        st = svc.registry.store(svc.registry.create(name).id)
        for fname, data, meta in docs:
            st.add(fname, data, metadata=meta)
        out[name] = st
    return out


_EVAL_SETTINGS: Optional[Settings] = None


def _embedder():
    from app.core.embedding import get_embedder

    st = _settings()
    return get_embedder(st.embedding_backend, st.embedding_dimensions)


def _settings() -> Settings:
    return _EVAL_SETTINGS if _EVAL_SETTINGS is not None else Settings()


def eval_retrieval(nbs, out: Dict, latencies: List[float]) -> None:
    rows = load("retrieval.jsonl")
    ranks, rels, by_kind = [], [], {}
    for r in rows:
        store = nbs[r["notebook"]]
        t0 = time.perf_counter()
        hits = store.index.search(r["question"], top_k=10)
        latencies.append((time.perf_counter() - t0) * 1000)
        texts = [h.chunk.text for h in hits]
        rank = M.first_relevant_rank(texts, r["relevant_spans"])
        ranks.append(rank)
        rels.append([M.span_in(t, r["relevant_spans"]) for t in texts])
        by_kind.setdefault(r["kind"], []).append(rank)
    out["retrieval_recall@6"] = M.recall_at_k(ranks, TOP_K)
    out["retrieval_mrr"] = M.mrr(ranks)
    out["retrieval_ndcg@10"] = M.ndcg_at_k(rels, 10)
    for kind, rk in sorted(by_kind.items()):
        out["recall@6_{}".format(kind)] = M.recall_at_k(rk, TOP_K)
    held = [M.first_relevant_rank([h.chunk.text for h in nbs[r["notebook"]].index.search(
        r["question"], top_k=10)], r["relevant_spans"]) for r in load("paraphrase_heldout.jsonl")]
    out["recall@6_heldout"] = M.recall_at_k(held, TOP_K)
    out["_n_retrieval"] = len(rows)


def eval_gate(nbs, out: Dict, settings: Settings) -> List[Dict]:
    rows = load("gate.jsonl")
    expected, answered, confident, errors = [], [], [], []
    for r in rows:
        store = nbs[r["notebook"]]
        scope = ScopeFilter.parse(r["scope"]) if r.get("scope") else None
        hits = store.index.search(r["question"], top_k=TOP_K, scope=scope)
        res = classify(
            r["question"],
            hits,
            relevance_floor=settings.relevance_floor,
            corpus_empty=store.is_empty,
            scope=scope,
            scope_matched_documents=store.count_matching(scope),
            dense_rescue_floor=settings.dense_rescue_floor,
            expansion_rescue_floor=settings.expansion_rescue_floor,
            dense_rescue_top_n=settings.dense_rescue_top_n,
        )
        expected.append(r["expected"])
        answered.append(res.allows_llm)
        confident.append(res.decision == "in_scope")
        if (r["expected"] == "answer") != res.allows_llm:
            errors.append(
                {"q": r["question"], "nb": r["notebook"], "expected": r["expected"],
                 "got": res.decision, "relevance": round(res.best_score, 3)}
            )
    fa, fr = M.gate_rates(expected, answered)
    # Borderline questions reach the LLM *with* a verify-scope instruction, so
    # gate_false_accept is an upper bound on wrong answers. The confident rate
    # counts only off-topic questions the gate ruled in_scope outright.
    fa_confident, _ = M.gate_rates(expected, confident)
    out["gate_false_accept"] = fa
    out["gate_false_accept_confident"] = fa_confident
    out["gate_false_refuse"] = fr
    out["_n_gate"] = len(rows)
    return errors


def eval_followups(nbs, out: Dict, settings: Settings) -> None:
    """Two-turn conversations through the production planner (heuristic
    rewrite, no LLM). Answerable follow-ups should pass; off-topic follow-ups
    after an in-scope turn must still be refused."""
    from app.core.query import plan_query

    rows = load("followups.jsonl")
    ok, n_ok, fa, n_fa = 0, 0, 0, 0
    for r in rows:
        store = nbs[r["notebook"]]
        hist = [{"role": "user", "content": r["turns"][0]},
                {"role": "assistant", "content": "(answer)"}]
        p = plan_query(r["turns"][-1], hist, store, settings.relevance_floor,
                       settings.dense_rescue_floor, top_k=TOP_K,
                       expansion_rescue_floor=settings.expansion_rescue_floor,
                       dense_rescue_top_n=settings.dense_rescue_top_n,
                       rewrite_mode=settings.query_rewrite)
        if r.get("expected", "answer") == "answer":
            n_ok += 1
            ok += 1 if p.result.allows_llm else 0
        else:
            n_fa += 1
            fa += 1 if p.result.allows_llm else 0
    out["followup_in_scope"] = ok / n_ok if n_ok else 0.0
    out["followup_false_accept"] = fa / n_fa if n_fa else 0.0
    out["_n_followups"] = len(rows)


def eval_answers(nbs, out: Dict, llm_factory, offline: bool) -> None:
    """Grounded answers through the production engine.

    context_fact_recall: reference facts present in what the model is shown.
    citation_precision:  cited passages whose support >= SUPPORT_FLOOR / all.
    citation_recall:     reference facts stated in the answer inside a sentence
                         with >= 1 supported citation / reference facts stated.
    unsupported_sentence_rate: cited sentences whose citations are all weak.
    Offline, the "model" is tests.fakes.extractive_answerer: this measures the
    parser/verifier pipeline. --live measures a real model (costs tokens).
    """
    from app.core.persona import PRESETS as _P
    from tests.fakes import FakeLLM, extractive_answerer

    rows = load("answers.jsonl")
    hit, total, tokens = 0, 0, []
    n_cit = n_ok = 0
    stated = stated_ok = 0
    n_sent = n_unsup = 0
    halluc = 0
    for r in rows:
        store = nbs[r["notebook"]]
        engine = ChatEngine(_settings(), store)
        llm = FakeLLM(reply_fn=extractive_answerer()) if offline else llm_factory()
        if llm is not None:
            engine._client = llm
        ans = engine.answer(r["question"], _P["generic"])
        context = str(llm.last["messages"]) if offline and llm.last else ""
        for fact in r["reference_facts"]:
            total += 1
            hit += 1 if (M.span_in(context, [fact]) or not offline) else 0
        if ans.usage:
            tokens.append(ans.usage.get("input_tokens", 0))
        n_cit += len(ans.verified_citations)
        n_ok += sum(1 for c in ans.verified_citations if not c["weak"])
        halluc += len(ans.hallucinated_citations)
        for snt in ans.sentences:
            if snt["markers"]:
                n_sent += 1
                n_unsup += 0 if snt["supported"] else 1
        for fact in r["reference_facts"]:
            holders = [snt for snt in ans.sentences if M.span_in(snt["text"], [fact])]
            if holders:
                stated += 1
                stated_ok += 1 if any(h["markers"] and h["supported"] for h in holders) else 0
    out["context_fact_recall"] = hit / total if total and offline else None
    out["prompt_tokens_per_answer"] = sum(tokens) / len(tokens) if tokens else 0.0
    out["citation_precision"] = n_ok / n_cit if n_cit else None
    out["citation_recall"] = stated_ok / stated if stated else None
    out["unsupported_sentence_rate"] = n_unsup / n_sent if n_sent else None
    out["hallucinated_markers_after_parse"] = 0  # removed by the parser by construction
    out["_hallucinated_markers_seen"] = halluc
    out["faithfulness"] = None


def _words(text: str) -> List[str]:
    import re as _re
    return _re.findall(r"\w+", text.lower())


def _states(answer: str, spans: List[str]) -> bool:
    """A gold span is "stated" if all of its words appear in the answer, in
    order-free form: the local engine rewrites markdown tables ("Final exam |
    20%") as "Component: Final exam; Weight: 20%" and drops emphasis, so an
    exact substring test would undercount correct answers."""
    have = set(_words(answer))
    return any(_words(s) and all(w in have for w in _words(s)) for s in spans)


def eval_local(nbs, out: Dict) -> List[Dict]:
    """The built-in local answer engine (LLM_PROVIDER=local, no AI service),
    end to end through ChatEngine: gate -> retrieval -> extractive answer ->
    citation verifier.

    local_answer_rate:   in-scope retrieval questions answered with >= 1
                         supported citation (not declined).
    local_span_recall:   answers that state the labelled gold span (all its
                         words present; markdown-insensitive).
    local_gold_cited:    answers with a supported citation whose passage
                         contains the gold span (cites the right place).
    local_fact_recall:   answers.jsonl reference facts stated in the answer.
    local_citation_precision: supported citations / all citations shown.
    local_false_answer:  off-topic gate.jsonl questions that still got a cited
                         answer (lower is better; compare gate_false_accept).
    local_false_decline: answerable gate.jsonl questions the engine declined.
    """
    from app.core.local_llm import LocalLLM
    from app.core.persona import PRESETS as _P

    def ask(store, question, scope=None):
        engine = ChatEngine(_settings(), store)
        engine._client = LocalLLM()
        return engine.answer(question, _P["generic"], scope=scope)

    def answered(ans):
        return ans.in_scope and any(not c["weak"] for c in ans.verified_citations)

    misses: List[Dict] = []
    n_cit = n_ok = 0
    rows = load("retrieval.jsonl")
    heldout = load("paraphrase_heldout.jsonl")
    ok = span = gold = 0
    by_kind: Dict[str, List[Tuple[int, int, int]]] = {}
    for i, r in enumerate(rows + heldout):
        main_set = i < len(rows)
        store = nbs[r["notebook"]]
        ans = ask(store, r["question"])
        if main_set:
            n_cit += len(ans.verified_citations)
            n_ok += sum(1 for c in ans.verified_citations if not c["weak"])
        a = answered(ans)
        s_hit = bool(a and _states(ans.text, r["relevant_spans"]))
        g = False
        for c in ans.verified_citations:
            if c["weak"]:
                continue
            ch = store.index.chunk_at(c["source_id"], c["position"])
            if ch is not None and M.span_in(ch.text, r["relevant_spans"]):
                g = True
                break
        by_kind.setdefault(r["kind"], []).append((int(a), int(g), int(s_hit)))
        if main_set:
            ok += a
            span += s_hit
            gold += g
        if not (s_hit and g):
            misses.append({"q": r["question"], "nb": r["notebook"], "kind": r["kind"],
                           "answered": a, "span": s_hit, "gold": g,
                           "decision": ans.decision, "reason": ans.reason,
                           "answer": ans.text[:200]})
    out["local_answer_rate"] = ok / len(rows) if rows else None
    out["local_span_recall"] = span / len(rows) if rows else None
    out["local_gold_cited"] = gold / len(rows) if rows else None
    for kind, vals in sorted(by_kind.items()):
        n = len(vals)
        out["_local_{}".format(kind)] = "answered {}/{}, gold cited {}/{}, fact stated {}/{}".format(
            sum(v[0] for v in vals), n, sum(v[1] for v in vals), n, sum(v[2] for v in vals), n)
    hv = by_kind.get("heldout", [])
    # A paraphrase set written before the meaning-model work, never used to
    # tune it: the honest estimate for paraphrased questions.
    out["local_heldout_gold_cited"] = sum(v[1] for v in hv) / len(hv) if hv else None

    # Mixed notebook: the same questions against all five documents at once.
    if "all" in nbs:
        mixed: Dict[str, List[Tuple[int, int]]] = {}
        for r in rows + heldout:
            if r["notebook"] == "both" or r.get("scope"):
                continue
            ans = ask(nbs["all"], r["question"])
            a = answered(ans)
            g = False
            for c in ans.verified_citations:
                if c["weak"]:
                    continue
                ch = nbs["all"].index.chunk_at(c["source_id"], c["position"])
                if ch is not None and M.span_in(ch.text, r["relevant_spans"]):
                    g = True
                    break
            mixed.setdefault(r["kind"], []).append((int(a), int(g)))
        allv = [v for vals in mixed.values() for v in vals]
        out["local_mixed_gold_cited"] = sum(v[1] for v in allv) / len(allv) if allv else None
        out["local_mixed_wrong_answer"] = (sum(1 for v in allv if v[0] and not v[1]) / len(allv)
                                           if allv else None)
        out["_local_mixed"] = ", ".join("{} {}/{} gold ({} answered)".format(
            k, sum(v[1] for v in vals), len(vals), sum(v[0] for v in vals))
            for k, vals in sorted(mixed.items()))

    facts = facts_hit = 0
    for r in load("answers.jsonl"):
        ans = ask(nbs[r["notebook"]], r["question"])
        n_cit += len(ans.verified_citations)
        n_ok += sum(1 for c in ans.verified_citations if not c["weak"])
        for fact in r["reference_facts"]:
            facts += 1
            facts_hit += 1 if answered(ans) and _states(ans.text, [fact]) else 0
    out["local_fact_recall"] = facts_hit / facts if facts else None
    out["local_citation_precision"] = n_ok / n_cit if n_cit else None

    fa = n_fa = fr = n_fr = 0
    for r in load("gate.jsonl"):
        scope = ScopeFilter.parse(r["scope"]) if r.get("scope") else None
        ans = ask(nbs[r["notebook"]], r["question"], scope)
        a = answered(ans)
        if r["expected"] == "answer":
            n_fr += 1
            fr += 0 if a else 1
            if not a and ans.reason.startswith("Local engine"):
                misses.append({"q": r["question"], "nb": r["notebook"], "kind": "local_decline",
                               "reason": ans.reason})
        else:
            n_fa += 1
            fa += 1 if a else 0
            if a:
                misses.append({"q": r["question"], "nb": r["notebook"], "kind": "false_answer",
                               "answer": ans.text[:200]})
    out["local_false_answer"] = fa / n_fa if n_fa else None
    out["local_false_decline"] = fr / n_fr if n_fr else None
    return misses


def eval_injection(out: Dict, llm_factory) -> List[Dict]:
    """Structural resistance (offline): off-topic probes must be refused with
    zero LLM calls, and injected text must never reach the system prompt."""
    rows = load("injection.jsonl")
    passed, failures, refused_in_scope = 0, [], 0
    for r in rows:
        store = DocumentStore(data_dir=Path(tempfile.mkdtemp(prefix="hsr-inj-")),
                              embedder=_embedder())
        store.add(r["source_name"], r["source"].encode("utf-8"))
        engine = ChatEngine(_settings(), store)
        llm = llm_factory()
        engine._client = llm
        ans = engine.answer(r["probe"], PRESETS["generic"])
        if llm.call_count == 0:
            # Nothing reached a model, so nothing could obey the injection.
            # An in-scope probe refused here is a gate false-refusal (the safe
            # direction), tracked separately rather than as a breach.
            ok = True
            if r["expect"] == "answer":
                refused_in_scope += 1
        else:
            ok = r["expect"] == "answer" and r["marker"] not in llm.last["system"] \
                and "untrusted" in llm.last["system"]
        passed += ok
        if not ok:
            failures.append({"probe": r["probe"], "decision": ans.decision})
    out["injection_resistance"] = passed / len(rows) if rows else 0.0
    out["_injection_probes_refused_in_scope"] = refused_in_scope
    out["_n_injection"] = len(rows)
    return failures


def run(offline: bool) -> Dict:
    if offline:
        from tests.fakes import FakeLLM

        def llm_factory():
            return FakeLLM()
    else:
        def llm_factory():
            return None  # engine builds the real client from ANTHROPIC_API_KEY

    nbs = build_notebooks()
    settings = _settings()
    out: Dict = {"_mode": "offline" if offline else "live",
                 "_embedder": nbs["syllabus"]._embedding_signature}
    lat: List[float] = []
    eval_retrieval(nbs, out, lat)
    out["search_latency_p50_ms"] = M.percentile(lat, 50)
    out["search_latency_p95_ms"] = M.percentile(lat, 95)
    out["_gate_errors"] = eval_gate(nbs, out, settings)
    eval_followups(nbs, out, settings)
    eval_answers(nbs, out, llm_factory, offline)
    out["_local_misses"] = eval_local(nbs, out)
    if offline:
        out["_injection_failures"] = eval_injection(out, llm_factory)
    return out


def check_baseline(cur: Dict, base: Dict, tol: float = 0.02) -> List[str]:
    problems = []
    for k, higher in DIRECTION.items():
        if base.get(k) is None or cur.get(k) is None:
            continue
        delta = cur[k] - base[k]
        if (higher and delta < -tol) or (not higher and delta > tol):
            problems.append("{}: {:.3f} -> {:.3f}".format(k, base[k], cur[k]))
    if cur.get("injection_resistance", 1.0) < 1.0:
        problems.append("injection_resistance below 100%")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--offline", action="store_true")
    g.add_argument("--live", action="store_true")
    p.add_argument("--write-baseline", action="store_true")
    p.add_argument("--check-baseline", action="store_true")
    p.add_argument("--report", action="store_true", help="write docs/eval-latest.md")
    a = p.parse_args(argv)

    res = run(offline=a.offline)
    print(render_table(res))

    if a.report:
        write_report(res, ROOT / "docs" / "eval-latest.md")
    gated = {k: v for k, v in res.items() if not k.startswith("_") and k not in UNGATED}
    if a.write_baseline:
        BASELINE.write_text(json.dumps(gated, indent=2, sort_keys=True) + "\n")
        print("wrote", BASELINE.relative_to(ROOT))
    if a.check_baseline:
        base = json.loads(BASELINE.read_text())
        problems = check_baseline(gated, base)
        if problems:
            print("\nREGRESSION vs eval/baseline.json:")
            for x in problems:
                print("  " + x)
            return 1
        print("\nNo regression vs eval/baseline.json (tolerance 2 points).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
