"""Local cross-encoder reranker (ONNX, no torch, no network).

A cross-encoder reads the question and one passage together and scores how
well the passage answers it; that is more precise than the retrievers'
independent vectors, but too slow to run over a whole notebook. So it only
reorders a small pool (``RERANK_POOL``, default 20) that hybrid retrieval
already found, and the best ``TOP_K`` go to the answer engine.

It runs after the scope gate (``app.core.query.select_context``) and never
changes the gate's decision: the gate still reads the calibrated BM25/dense
signals, so the reranker cannot raise false-accept.

The model directory (default ``models/reranker``, ``RERANKER_MODEL_DIR``) holds
``onnx/model*.onnx`` + ``tokenizer.json``; ``scripts/hsr-local-setup.sh --ai``
downloads a pinned revision with sha256 checks. Nothing is downloaded here.
"""

from __future__ import annotations

import os
import platform
import threading
from pathlib import Path
from typing import List, Optional, Sequence

DEFAULT_RERANKER_DIR = "models/reranker"
DEFAULT_POOL = 20


def reranker_dir() -> Path:
    raw = os.getenv("RERANKER_MODEL_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parents[2] / DEFAULT_RERANKER_DIR


def _onnx_candidates(d: Path) -> List[Path]:
    arm = platform.machine().lower() in {"arm64", "aarch64"}
    names = (["model_qint8_arm64.onnx", "model_quint8_avx2.onnx"] if arm
             else ["model_quint8_avx2.onnx", "model_qint8_arm64.onnx"])
    names += ["model_quantized.onnx", "model_int8.onnx", "model.onnx"]
    out = [d / "onnx" / n for n in names] + [d / n for n in names]
    return [p for p in out if p.is_file()]


class OnnxCrossEncoder:
    """Deterministic: same inputs, same order (ties keep retrieval order)."""

    max_tokens = 384
    batch_size = 16

    def __init__(self, directory=None):
        import json

        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(directory) if directory is not None else reranker_dir()
        cands = _onnx_candidates(d)
        tok_path = d / "tokenizer.json"
        if not cands or not tok_path.is_file():
            raise FileNotFoundError(
                "No ONNX reranker in {} (expected onnx/model*.onnx and tokenizer.json). "
                "Run scripts/hsr-local-setup.sh --ai to install one.".format(d))
        info = d / "model_id.txt"
        self.model_id = (info.read_text(encoding="utf-8").strip() if info.is_file() else "") or d.name
        self.onnx_file = cands[0].name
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
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        opts.log_severity_level = 3
        self._sess = ort.InferenceSession(str(cands[0]), sess_options=opts,
                                          providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}
        self._lock = threading.Lock()
        self.name = "onnx:{}".format(self.model_id.split("/")[-1])

    def scores(self, query: str, passages: Sequence[str]) -> List[float]:
        np = self._np
        out: List[float] = []
        for a in range(0, len(passages), self.batch_size):
            pairs = [(query, p if p.strip() else " ") for p in passages[a:a + self.batch_size]]
            with self._lock:
                enc = self._tok.encode_batch(pairs)
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
                feed = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self._inputs:
                    feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
                logits = self._sess.run(None, feed)[0]
            logits = np.asarray(logits).reshape(len(pairs), -1)[:, 0]
            out.extend(float(x) for x in logits)
        return out

    def rerank(self, query: str, hits):
        if not hits:
            return hits
        sc = self.scores(query, [h.chunk.text for h in hits])
        order = sorted(range(len(hits)), key=lambda i: (-round(sc[i], 6), i))
        return [hits[i] for i in order]


_cache: dict = {}
_cache_lock = threading.Lock()


def load_reranker(directory=None) -> Optional[OnnxCrossEncoder]:
    """The ONNX reranker or None (missing model or packages), cached."""
    d = str(Path(directory) if directory is not None else reranker_dir())
    with _cache_lock:
        if d not in _cache:
            try:
                _cache[d] = OnnxCrossEncoder(d)
            except Exception:
                import logging
                logging.getLogger(__name__).warning(
                    "Local reranker unavailable in %s; continuing without it.", d, exc_info=True)
                _cache[d] = None
        return _cache[d]


def reset_reranker() -> None:
    with _cache_lock:
        _cache.clear()
