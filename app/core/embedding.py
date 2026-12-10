"""Dense vector embeddings — the *hybrid* half of hybrid scoped RAG.

The predecessor was BM25 only, and documented why: a transformer embedder means
either an API key (cost, network) or a multi-hundred-megabyte download. Both are
real costs, and the scope gate runs on *every* question, so the embedder must be
cheap.

This module keeps that constraint and still adds a genuine semantic signal, by
making the embedder pluggable with a zero-dependency default:

``HashingEmbedder`` (default)
    Character n-gram hashing into a fixed-width L2-normalised vector. No
    dependencies, no download, deterministic, microseconds per chunk. It is
    *not* a semantic model — it will not learn that "exam" relates to
    "midterm". What it does provide is robustness to the failure mode BM25
    cannot handle at all: morphological and spelling variation. "enrolment"
    vs "enrollment", "returns" vs "return", "syllabus" vs "syllabi" share
    character n-grams and therefore cosine similarity, while BM25 sees
    unrelated tokens.

``SentenceTransformerEmbedder`` (optional)
    True semantic embeddings via ``sentence-transformers``, used automatically
    when the package is installed and ``EMBEDDING_BACKEND=sentence-transformers``
    is set. This is the upgrade path for a reviewer who wants real dense
    retrieval and is willing to accept the download.

Being explicit about this matters more than overselling it: the hashing default
buys lexical robustness, not semantic understanding. The *fusion* architecture
in ``retrieval.py`` is what makes the system hybrid, and it is unchanged when
you swap the backend — which is the point of the interface.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import unicodedata
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

# 1024 dimensions: wide enough that hash collisions between distinct n-grams are
# rare at corpus sizes this project targets, narrow enough that a dot product
# over pure Python lists stays fast. Measured on the bundled corpora, scoring
# 1,000 chunks takes ~12 ms.
DEFAULT_DIMENSIONS = 1024

# Character n-gram width. 3 and 4 together capture both short morphological
# stems ("ret", "urn") and longer distinctive fragments ("retu", "turn"),
# which is what gives the variant-spelling robustness described above.
_NGRAM_SIZES = (3, 4)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'_-]*")
# Unicode words for non-ASCII text, mirroring retrieval.tokenize(): NFKC, every
# script. ASCII text keeps the _WORD_RE path, so its vectors are bit-identical
# to v1; only text containing non-ASCII characters embeds differently.
_UWORD_RE = re.compile(r"[^\W_][\w'-]*", re.UNICODE)


def vector_signature(embedder: "Embedder") -> str:
    """Identifies the vector space for the vector cache.

    ``name:dimensions`` as before, plus ``:vN`` once an embedder bumps its
    ``vector_version``. Gate calibrations stay keyed on ``name:dimensions``
    (services.apply_calibration): a version bump that leaves the similarity
    scale unchanged should not discard measured floors.
    """
    base = "{}:{}".format(embedder.name, embedder.dimensions)
    version = getattr(embedder, "vector_version", 1)
    return base if version <= 1 else "{}:v{}".format(base, version)


def _words(text: str) -> List[str]:
    if text.isascii():
        return _WORD_RE.findall(text.lower())
    return _UWORD_RE.findall(unicodedata.normalize("NFKC", text).lower())


class Embedder:
    """Interface for anything that turns text into a fixed-width vector."""

    name = "base"
    dimensions = DEFAULT_DIMENSIONS

    def embed(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        """Embed a search query. Asymmetric models override this to add the
        query instruction their training expects."""
        return self.embed(text)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors.

    Both embedders return L2-normalised vectors, so this is a plain dot product.
    The normalisation check is deliberately absent: it would cost a pass over
    every vector on every query to catch a bug that the unit tests already
    cover.
    """
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _l2_normalize(vector: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class HashingEmbedder(Embedder):
    """Deterministic character-n-gram hashing embedder. No dependencies.

    Uses the *signed* hashing trick: each n-gram hashes to a bucket index and,
    independently, to a sign. Without the sign, every collision adds energy to a
    bucket and unrelated documents drift toward mutual similarity; with it,
    collisions cancel in expectation and the similarity estimate stays unbiased.
    """

    name = "hashing"
    # Bump when the same text would embed to a different vector, so cached
    # vectors from the old scheme are never mixed with new query vectors.
    # v2: non-ASCII text is tokenized with Unicode words (ASCII unchanged).
    vector_version = 2

    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS):
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions
        # blake2b with a small digest is markedly faster than sha256 here and
        # the cryptographic properties are irrelevant — only uniformity matters.
        self._digest_size = 8

    def _bucket(self, token: str) -> tuple:
        digest = hashlib.blake2b(
            token.encode("utf-8"), digest_size=self._digest_size
        ).digest()
        value = int.from_bytes(digest, "big")
        index = value % self.dimensions
        sign = 1.0 if (value >> 63) & 1 else -1.0
        return index, sign

    def embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        if not text:
            return vector

        words = _words(text)
        if not words:
            return vector

        for word in words:
            # The whole word carries the strongest signal, so weight it above
            # its fragments; n-grams exist to survive variation, not to replace
            # exact matching.
            index, sign = self._bucket(word)
            vector[index] += sign * 2.0

            # Boundary markers make a prefix n-gram distinct from the same
            # letters mid-word, which preserves stem information.
            padded = "^{}$".format(word)
            for n in _NGRAM_SIZES:
                if len(padded) < n:
                    continue
                for i in range(len(padded) - n + 1):
                    gram = padded[i : i + n]
                    index, sign = self._bucket(gram)
                    vector[index] += sign

        # Sublinear damping, mirroring BM25's treatment of term frequency: a
        # word occurring twenty times should not dominate one occurring twice.
        damped = [
            math.copysign(math.log1p(abs(v)), v) if v else 0.0 for v in vector
        ]
        return _l2_normalize(damped)


class SentenceTransformerEmbedder(Embedder):  # pragma: no cover - optional path
    """Real semantic embeddings, when the optional dependency is present."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "EMBEDDING_BACKEND=sentence-transformers requires the optional "
                "dependency. Install it with: pip install sentence-transformers"
            ) from exc

        logger.info("Loading sentence-transformers model %s", model_name)
        self._model = SentenceTransformer(model_name)
        self.dimensions = int(self._model.get_sentence_embedding_dimension())
        self.model_name = model_name
        # The model name is part of the cache signature: two models with the
        # same dimensionality produce incomparable vectors.
        self.name = "sentence-transformers:{}".format(model_name)
        low = model_name.lower()
        # Asymmetric retrieval models expect instruction prefixes.
        if "e5" in low:
            self._q_prefix, self._p_prefix = "query: ", "passage: "
        elif "bge" in low and "-m3" not in low:
            self._q_prefix, self._p_prefix = (
                "Represent this sentence for searching relevant passages: ", "")
        else:
            self._q_prefix = self._p_prefix = ""
        self._lock = threading.Lock()

    def embed(self, text: str) -> List[float]:
        return self.embed_batch([text])[0]

    def embed_query(self, text: str) -> List[float]:
        return self._encode([self._q_prefix + text])[0]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        return self._encode([self._p_prefix + t for t in texts])

    def _encode(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        # The model is not documented as thread-safe and FastAPI serves from a
        # worker pool.
        with self._lock:
            vectors = self._model.encode(
                list(texts), normalize_embeddings=True, show_progress_bar=False
            )
        return [[float(v) for v in vec] for vec in vectors]


# --- optional neural meaning model (local ONNX, no torch) -----------------

# Where scripts/hsr-local-setup.sh --meaning-model puts the model: inside the
# project, so it travels with the install and never needs the network again.
DEFAULT_MODEL_DIR = "models/meaning"

# Dense-rescue floors measured with eval/run.py (see docs/meaning-model.md),
# used when the database has no calibration row for the model. Unknown models
# keep rescue disabled (apply_calibration), as before.
MEASURED_RESCUE_FLOORS = {
    "paraphrase-multilingual-minilm-l12-v2": 0.40,
}


def model_dir() -> "Path":
    import os
    from pathlib import Path
    raw = os.getenv("EMBEDDING_MODEL_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parents[2] / DEFAULT_MODEL_DIR


class OnnxEmbedder(Embedder):
    """A small sentence-embedding model (MiniLM / e5-small family) run locally
    with onnxruntime + tokenizers: no torch, no network. The model directory
    holds ``onnx/model*.onnx`` (or ``model.onnx``) and ``tokenizer.json``;
    nothing is downloaded here, ever. Mean pooling + L2 normalisation, as the
    sentence-transformers models were trained."""

    vector_version = 1
    max_tokens = 256
    batch_size = 32

    def __init__(self, directory=None):
        import json
        from pathlib import Path
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(directory) if directory is not None else model_dir()
        candidates = [d / "onnx" / "model_quantized.onnx", d / "onnx" / "model.onnx",
                      d / "model_quantized.onnx", d / "model.onnx"]
        onnx_path = next((p for p in candidates if p.is_file()), None)
        tok_path = d / "tokenizer.json"
        if onnx_path is None or not tok_path.is_file():
            raise FileNotFoundError(
                "No ONNX meaning model in {} (expected onnx/model*.onnx and tokenizer.json). "
                "Run scripts/hsr-local-setup.sh --meaning-model to install one.".format(d))
        model_id = d.name
        info = d / "model_id.txt"
        if info.is_file():
            model_id = info.read_text(encoding="utf-8").strip() or model_id
        self.model_id = model_id
        self._np = np
        self._tok = Tokenizer.from_file(str(tok_path))
        self._tok.enable_truncation(max_length=self.max_tokens)
        pad_id = 0
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            pad_id = int(cfg.get("pad_token_id", 0) or 0)
        except (OSError, ValueError):
            pass
        self._tok.enable_padding(pad_id=pad_id)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, (__import__("os").cpu_count() or 2)))
        opts.log_severity_level = 3
        self._sess = ort.InferenceSession(str(onnx_path), sess_options=opts,
                                          providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}
        low = model_id.lower()
        if "e5" in low:
            self._q_prefix, self._p_prefix = "query: ", "passage: "
        else:
            self._q_prefix = self._p_prefix = ""
        self._lock = threading.Lock()
        self.name = "onnx:{}".format(model_id.split("/")[-1])
        self.dimensions = len(self._encode(["dimension probe"])[0])
        self.rescue_floor = MEASURED_RESCUE_FLOORS.get(model_id.split("/")[-1].lower())
        self.rescue_top_n = 2

    def embed(self, text: str) -> List[float]:
        return self.embed_batch([text])[0]

    def embed_query(self, text: str) -> List[float]:
        return self._encode([self._q_prefix + text])[0]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        return self._encode([self._p_prefix + t for t in texts])

    def _encode(self, texts: Sequence[str]) -> List[List[float]]:
        np = self._np
        out: List[List[float]] = []
        for a in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[a:a + self.batch_size]]
            with self._lock:
                enc = self._tok.encode_batch(batch)
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
                feed = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self._inputs:
                    feed["token_type_ids"] = np.zeros_like(ids)
                hidden = self._sess.run(None, feed)[0]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            out.extend([float(x) for x in row] for row in pooled)
        return out


_EMBEDDER: Optional[Embedder] = None
_EMBEDDER_LOCK = threading.Lock()


def build_embedder(backend: str, dimensions: int = DEFAULT_DIMENSIONS) -> Embedder:
    """Construct an embedder, falling back to hashing if the optional one fails.

    A missing optional dependency must not prevent the app from starting: the
    whole system still works on the hashing backend, so degrading loudly is
    better than refusing to boot.
    """
    import importlib.util
    import os

    choice = (backend or "hashing").strip().lower()
    if choice == "auto":
        # Semantic embeddings when the optional package is installed,
        # hashing otherwise (M3 default).
        choice = "st" if importlib.util.find_spec("sentence_transformers") else "hashing"
    if choice in {"onnx", "neural", "meaning"}:
        try:
            return OnnxEmbedder()
        except Exception:
            logger.warning(
                "Could not load the local ONNX meaning model; falling back to "
                "the built-in hashing embedder.", exc_info=True)
            return HashingEmbedder(dimensions)
    if choice in {"sentence-transformers", "sentence_transformers", "st"}:
        try:
            return SentenceTransformerEmbedder(
                os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
        except Exception:
            logger.warning(
                "Could not initialise the sentence-transformers backend; "
                "falling back to the built-in hashing embedder.",
                exc_info=True,
            )
            return HashingEmbedder(dimensions)
    if choice not in {"hashing", "hash", "default"}:
        logger.warning(
            "Unknown EMBEDDING_BACKEND '%s'; using the hashing embedder.", backend
        )
    return HashingEmbedder(dimensions)


def get_embedder(
    backend: str = "hashing", dimensions: int = DEFAULT_DIMENSIONS
) -> Embedder:
    """Process-wide embedder singleton.

    Shared because the sentence-transformers backend is expensive to construct
    and holds a model in memory; the hashing one is stateless either way.
    """
    global _EMBEDDER
    if _EMBEDDER is None:
        with _EMBEDDER_LOCK:
            if _EMBEDDER is None:
                _EMBEDDER = build_embedder(backend, dimensions)
    return _EMBEDDER


def reset_embedder() -> None:
    """Drop the cached embedder (used by tests that switch backends)."""
    global _EMBEDDER
    with _EMBEDDER_LOCK:
        _EMBEDDER = None
