"""The built-in meaning model: latent semantic analysis learned from the
notebook's own documents. Pure Python + NumPy, no download, deterministic.

Why LSA: words that keep the same company in *your* documents ("refund",
"money", "credit", "bank") end up close together in a low-rank space, so a
question can match a passage it shares few words with. It is trained on the
chunks of one notebook, so it only knows that notebook's vocabulary; an
off-topic question made of words the notebook never uses has no vector at all,
which keeps the scope gate honest.

How: passage-window x term TF-IDF matrix (windows of a few sentences cut from
the chunks, so even a short notebook gives the model hundreds of co-occurrence
samples) (terms stemmed with app.core.lexicon, rows
L2-normalised) -> truncated SVD -> each chunk and question is folded into the
k-dimensional space (x @ V_k) and compared by cosine. Term vectors (V_k * S_k)
give learned co-occurrence neighbours for query expansion. Small corpora (fewer
than MIN_UNITS windows or MIN_VOCAB terms) get no model: callers fall back to
the hashing embedder alone.

Incremental: new chunks are folded into the current model immediately; the
model is retrained when the corpus has grown or shrunk by more than
RETRAIN_GROWTH since it was trained. Training is deterministic (exact SVD for
small matrices, fixed-seed randomized SVD for large ones), so the same chunks
always give the same model. Models can be cached to disk keyed by a
fingerprint of the chunk ids and SEMANTIC_VERSION.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from app.core.lexicon import SYNONYMS, stem

try:  # NumPy is a core requirement since the meaning model; degrade without it.
    import numpy as _np
except ImportError:  # pragma: no cover - exercised by a monkeypatched test
    _np = None

logger = logging.getLogger(__name__)

SEMANTIC_VERSION = 1
MIN_UNITS = 24          # training windows; fewer -> no model (hashing only)
MIN_CHUNKS = 2
WINDOW_WORDS = 30       # a training window is ~this many words of running text
MIN_VOCAB = 30
MAX_VOCAB = 8000
MAX_TRAIN_CHUNKS = 20000
RANK = 96
RETRAIN_GROWTH = 0.25
SYNONYM_WEIGHT = 0.5


def available() -> bool:
    return _np is not None


def term_counts(term_freqs: Dict[str, int]) -> Counter:
    """Retrieval tokens -> stemmed term counts (the model's vocabulary)."""
    out: Counter = Counter()
    for t, f in term_freqs.items():
        if t.isdigit():
            continue
        out[stem(t)] += f
    return out


def fingerprint(chunk_ids: Sequence[str]) -> str:
    h = hashlib.sha256("semantic-v{}".format(SEMANTIC_VERSION).encode())
    for cid in chunk_ids:
        h.update(cid.encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:32]


def _svd(rows: List[Tuple[List[int], List[float]]], n_terms: int, k: int):
    """Top-k right singular vectors and values of the sparse row matrix."""
    n = len(rows)
    if n * n_terms <= 6_000_000:
        x = _np.zeros((n, n_terms), dtype=_np.float64)
        for i, (cols, vals) in enumerate(rows):
            x[i, cols] = vals
        _, s, vt = _np.linalg.svd(x, full_matrices=False)
        return s[:k], vt[:k].T
    # Randomized SVD (Halko et al.), fixed seed: deterministic.
    r_idx = _np.concatenate([_np.full(len(c), i, dtype=_np.int64) for i, (c, _) in enumerate(rows)])
    c_idx = _np.concatenate([_np.asarray(c, dtype=_np.int64) for c, _ in rows])
    v_val = _np.concatenate([_np.asarray(v, dtype=_np.float64) for _, v in rows])

    def x_dot(m):      # (n_terms, p) -> (n, p)
        out = _np.zeros((n, m.shape[1]))
        for a in range(0, len(v_val), 200_000):
            b = a + 200_000
            _np.add.at(out, r_idx[a:b], v_val[a:b, None] * m[c_idx[a:b]])
        return out

    def xt_dot(m):     # (n, p) -> (n_terms, p)
        out = _np.zeros((n_terms, m.shape[1]))
        for a in range(0, len(v_val), 200_000):
            b = a + 200_000
            _np.add.at(out, c_idx[a:b], v_val[a:b, None] * m[r_idx[a:b]])
        return out

    rng = _np.random.default_rng(1234)
    p = min(n_terms, k + 12)
    q, _ = _np.linalg.qr(x_dot(rng.standard_normal((n_terms, p))))
    for _ in range(2):
        q, _ = _np.linalg.qr(xt_dot(q))
        q, _ = _np.linalg.qr(x_dot(q))
    b = xt_dot(q).T                     # (p, n_terms)
    _, s, vt = _np.linalg.svd(b, full_matrices=False)
    return s[:k], vt[:k].T


class SemanticModel:
    def __init__(self, vocab: Dict[str, int], idf, proj, term_vecs, fp: str, n_trained: int,
                 n_chunks: int = 0):
        self.vocab = vocab
        self.idf = idf                   # (V,)
        self.proj = proj                 # (V, k)   x @ proj -> k-dim vector
        self.term_vecs = term_vecs       # (V, k)   L2-normalised, for neighbours
        self.fingerprint = fp
        self.n_trained = n_trained       # training windows
        self.n_chunks = n_chunks         # chunks those windows came from
        self.terms = sorted(vocab, key=vocab.get)
        self._nbr_cache: Dict[str, List[Tuple[str, float]]] = {}

    @property
    def dimensions(self) -> int:
        return int(self.proj.shape[1])

    # --- training ------------------------------------------------------

    @classmethod
    def train(cls, docs: Sequence[Counter], chunk_ids: Sequence[str]) -> Optional["SemanticModel"]:
        """Train on training windows (see units_for_chunks); ``chunk_ids`` only
        feed the fingerprint."""
        if _np is None or len(docs) < MIN_UNITS or len(chunk_ids) < MIN_CHUNKS:
            return None
        if len(docs) > MAX_TRAIN_CHUNKS:   # deterministic stride sample
            step = len(docs) / MAX_TRAIN_CHUNKS
            docs = [docs[int(i * step)] for i in range(MAX_TRAIN_CHUNKS)]
        n = len(docs)
        df: Counter = Counter()
        for d in docs:
            df.update(d.keys())
        min_df = 2
        # Very rare terms are noise for co-occurrence statistics.
        cands = [(t, c) for t, c in df.items() if c >= min_df and len(t) > 1]
        cands.sort(key=lambda tc: (-tc[1], tc[0]))
        cands = cands[:MAX_VOCAB]
        if len(cands) < MIN_VOCAB:
            return None
        vocab = {t: i for i, (t, _) in enumerate(sorted(cands))}
        idf = _np.zeros(len(vocab))
        for t, i in vocab.items():
            idf[i] = math.log(1.0 + n / df[t])
        rows = []
        for d in docs:
            cols, vals = [], []
            for t, f in d.items():
                j = vocab.get(t)
                if j is not None:
                    cols.append(j)
                    vals.append((1.0 + math.log(f)) * idf[j])
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            rows.append((cols, [v / norm for v in vals]))
        k = max(2, min(RANK, n - 1, len(vocab) - 1))
        s, v = _svd(rows, len(vocab), k)
        keep = s > 1e-9
        s, v = s[keep], v[:, keep]
        if v.shape[1] < 2:
            return None
        # Sign convention: largest-magnitude entry of each component positive,
        # so the model is identical across platforms/BLAS builds.
        signs = _np.sign(v[_np.argmax(_np.abs(v), axis=0), _np.arange(v.shape[1])])
        signs[signs == 0] = 1.0
        v = v * signs
        tv = v * s
        tv = tv / (_np.linalg.norm(tv, axis=1, keepdims=True) + 1e-12)
        return cls(vocab, idf, v, tv, fingerprint(chunk_ids), len(docs), len(chunk_ids))

    # --- persistence ---------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        _np.savez(tmp, terms=_np.array(self.terms), idf=self.idf, proj=self.proj,
                  term_vecs=self.term_vecs, meta=_np.array([self.fingerprint, str(self.n_trained),
                                                            str(SEMANTIC_VERSION), str(self.n_chunks)]))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, fp: str) -> Optional["SemanticModel"]:
        if _np is None or not path.exists():
            return None
        try:
            z = _np.load(path, allow_pickle=False)
            meta = [str(x) for x in z["meta"]]
            if meta[0] != fp or meta[2] != str(SEMANTIC_VERSION):
                return None
            terms = [str(t) for t in z["terms"]]
            return cls({t: i for i, t in enumerate(terms)}, z["idf"], z["proj"], z["term_vecs"],
                       meta[0], int(meta[1]), int(meta[3]) if len(meta) > 3 else 0)
        except Exception:
            logger.warning("Ignoring an unreadable meaning-model cache %s", path, exc_info=True)
            return None

    # --- use -----------------------------------------------------------

    def vector(self, counts: Counter, expand: bool = False):
        """L2-normalised k-dim vector for stemmed term counts, or None when
        none of the terms is in the model's vocabulary."""
        cols: Dict[int, float] = {}
        for t, f in counts.items():
            j = self.vocab.get(t)
            if j is not None:
                cols[j] = cols.get(j, 0.0) + (1.0 + math.log(f)) * float(self.idf[j])
            if expand:
                for syn in SYNONYMS.get(t, ()):
                    js = self.vocab.get(syn)
                    if js is not None and js not in cols:
                        cols[js] = SYNONYM_WEIGHT * float(self.idf[js])
        if not cols:
            return None
        idx = _np.fromiter(cols.keys(), dtype=_np.int64)
        val = _np.fromiter(cols.values(), dtype=_np.float64)
        vec = val @ self.proj[idx]
        norm = float(_np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else None

    def embed_text(self, text: str, expand: bool = False):
        from app.core.retrieval import tokenize
        return self.vector(term_counts(Counter(tokenize(text))), expand=expand)

    def known(self, text: str) -> float:
        """Share of the text's content terms the model knows (0..1)."""
        from app.core.retrieval import tokenize
        c = term_counts(Counter(tokenize(text)))
        if not c:
            return 0.0
        return sum(1 for t in c if t in self.vocab) / len(c)

    def neighbours(self, term: str, n: int = 5, min_sim: float = 0.55) -> List[Tuple[str, float]]:
        """Learned co-occurrence neighbours of a (stemmed) term."""
        key = "{}|{}|{}".format(term, n, min_sim)
        hit = self._nbr_cache.get(key)
        if hit is not None:
            return hit
        j = self.vocab.get(term)
        out: List[Tuple[str, float]] = []
        if j is not None:
            sims = self.term_vecs @ self.term_vecs[j]
            sims[j] = -1.0
            order = _np.argsort(-sims, kind="stable")[: n]
            out = [(self.terms[i], float(sims[i])) for i in order if sims[i] >= min_sim]
        self._nbr_cache[key] = out
        return out

    def similarity(self, a, b) -> float:
        if a is None or b is None:
            return 0.0
        return float(a @ b)


_SENT = None


def units_for_chunks(chunks: Iterable) -> List[Counter]:
    """Training windows: runs of whole sentences of about WINDOW_WORDS words,
    cut from each chunk's text (never across chunks)."""
    import re
    from app.core.retrieval import tokenize
    global _SENT
    if _SENT is None:
        _SENT = re.compile(r"(?<=[.!?;:])\s+|\n+")
    out: List[Counter] = []
    for c in chunks:
        cur: Counter = Counter()
        words = 0
        for sent in _SENT.split(getattr(c, "text", "") or ""):
            toks = tokenize(sent)
            if not toks:
                continue
            cur.update(term_counts(Counter(toks)))
            words += len(sent.split())
            if words >= WINDOW_WORDS:
                out.append(cur)
                cur, words = Counter(), 0
        if cur and (words >= WINDOW_WORDS // 3 or not out):
            out.append(cur)
    return out


def counts_for_chunks(chunks: Iterable) -> List[Counter]:
    return [term_counts(c.term_freqs) for c in chunks]
