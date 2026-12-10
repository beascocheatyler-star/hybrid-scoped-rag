# Meaning model

The local engine can match a question to a passage by *meaning*, not only by
shared words. There are two meaning models; neither calls a server when it
answers.

| | Built-in (default) | Neural (opt-in) |
|---|---|---|
| What | LSA: TF-IDF + truncated SVD (rank 96) trained on each notebook's own text | `paraphrase-multilingual-MiniLM-L12-v2`, quantized ONNX, 384-d |
| Download | none (pure Python + NumPy) | ~130 MB once, pinned revision + sha256 per file |
| Python | 3.9–3.13 | 3.10+ (`onnxruntime`, `tokenizers`) |
| Turn on | always on (`SEMANTIC_WEIGHT=1.0`, `QUERY_EXPANSION=true`) | `EMBEDDING_BACKEND=onnx`, `EMBEDDING_MODEL_DIR=…`, or the setup script's `--meaning-model` |
| Languages | the notebook's language | 50+ languages, question and source may differ |

## Built-in model (`app/core/semantic.py`)

- Trained per notebook on ~30-word sentence windows (`units_for_chunks`),
  idf `log(1 + n/df)`, `min_df` 2, rank 96, deterministic (sign convention,
  seeded randomized SVD for large inputs).
- Needs ≥ 24 windows from ≥ 2 chunks; smaller notebooks (or no NumPy) run on
  the hashing embedder alone.
- Used as a third ranked list in reciprocal-rank fusion (weight
  `SEMANTIC_WEIGHT`). New sources are folded in; the model retrains when the
  notebook grows by > 25 % or a source is removed. Cached at
  `<notebook>/semantic.npz`, keyed by a fingerprint of the chunk ids.
- **Query expansion** (`HybridIndex.expand_terms`, `app/core/lexicon.py`): a
  question word that never occurs in the notebook is swapped for an inflection
  or bundled synonym that does ("deliver" → "delivery"). Generic words are
  never swapped in (`NO_EXPANSION`).
- The scope gate still decides on the *original* words. Expansion can only
  lift a question to `borderline` when the expanded relevance reaches
  `EXPANSION_RESCUE_FLOOR` (0.50; the highest off-topic question on the eval
  reached 0.46), and the answer engine then uses its strict prompt.
- In the local answer engine the LSA cosine is a small sentence-scoring term
  (`MEANING_WEIGHT` 0.10) and learned neighbours with similarity ≥ 0.60 earn
  partial (0.6) coverage credit.

## Neural model (`OnnxEmbedder`, `app/core/embedding.py`)

- Mean-pooled sentence embeddings via `onnxruntime` + `tokenizers`; reads
  `model_id.txt` in `EMBEDDING_MODEL_DIR` (default `models/meaning`). A missing
  or broken model falls back to hashing with a warning.
- Dense rescue floor measured for this model: 0.40, on the mean of the top-2
  dense scores (`MEASURED_RESCUE_FLOORS`, `DENSE_RESCUE_TOP_N`).
- Meaning path in the local engine: when no sentence shares enough words but
  one sentence has cosine ≥ 0.65 to the question and leads the next different
  sentence by ≥ 0.08, the engine quotes that one sentence and says the match is
  by meaning, so the reader checks the citation.
- The setup script downloads the pinned files
  (`Xenova/paraphrase-multilingual-MiniLM-L12-v2@2c4055b1…`), checks every
  sha256, and verifies an offline load with sockets disabled. After that the
  app sets `HF_HUB_OFFLINE=1` and never downloads again.

## Measured (`eval/run.py --offline`, local engine)

| Metric | (a) hashing only | (b) built-in (default) | (c) neural |
|---|---|---|---|
| retrieval recall@6 | 0.872 | 0.896 | **0.960** |
| recall@6 paraphrase | 0.700 | 0.800 | **0.867** |
| recall@6 non-English | 0.533 | 0.533 | **0.933** |
| recall@6 held-out | 0.958 | 0.958 | 0.917 |
| gate false-accept (confident) | 0.171 (0.024) | 0.171 (0.024) | 0.171 (0.024) |
| gate false-refuse | 0.061 | 0.061 | **0.024** |
| paraphrases answered with the gold fact | 6/30 | 7/30 | 8/30 |
| non-English answered with the gold fact | 0/15 | 0/15 | 5/15 |
| held-out answered with the gold fact | 5/24 | 5/24 | 9/24 |
| wording-match (`local_span_recall`) | 0.680 | 0.696 | 0.744 |
| off-topic answered (`local_false_answer`) | 0 | 0 | 0 |
| answerable declined (`local_false_decline`) | 0.098 | 0.098 | 0.061 |
| citation precision | 0.969 | 1.000 | 1.000 |
| one notebook with all five documents: gold cited / wrong answer | 0.584 / 0.054 | 0.597 / 0.054 | 0.671 / 0.040 |

(a) is `SEMANTIC_WEIGHT=0 QUERY_EXPANSION=0`; (c) adds
`EMBEDDING_BACKEND=onnx`. The eval takes ~7 s for (a)/(b) and ~70 s for (c).

**Defaults.** The built-in model is on because it never lowers any measured
number and needs nothing. The neural model wins clearly (non-English,
held-out, false-refuse) but is opt-in: a 130 MB download, Python 3.10+, ~10×
slower eval, and it has not been run on a Mac.

## Tried and rejected

- An LSA-cosine gate rescue: on small notebooks LSA scores off-topic
  questions as high as real paraphrases; no floor separated them.
- Letting expanded words count in the gate's coverage: false-accept rose from
  0.171 to 0.244. The gate now keeps the original-word evidence.
- Training LSA on whole chunks: two notebooks had < 8 chunks; sentence windows
  fixed it.

## Honest notes

- The neural thresholds (0.65 / 0.08) and the 0.40 rescue floor were chosen
  on the tuning sets, but held-out rows were visible in the same debug dumps,
  so the held-out numbers for (c) are not a clean blind test.
- The built-in model's neighbours are noisy on small notebooks; it adds +1
  paraphrase and +1 lexical fact, not a step change.
- No cross-language dictionary: without the neural model, non-English
  questions are still not answered.
- In the all-documents notebook "What textbook do I need?" and "Do I have to
  come to lectures?" still quote Faraday; this also happens with hashing only.
