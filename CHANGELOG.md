# Changelog

## Unreleased — local AI (optional, on this machine)

### Added
- `LLM_PROVIDER=ollama`: a model served by Ollama on 127.0.0.1 writes chat
  answers from the retrieved passages only. Each sentence is checked before it
  is shown (`app/core/grounding.py`): valid [n] markers, numbers present in the
  cited passage, lexical support or (neural meaning model) cosine ≥
  `MEANING_SUPPORT`; mis-cited sentences are re-cited to the passage that
  supports them, unsupported ones are dropped. Empty/garbage/unverifiable
  replies, a stopped server or a timeout fall back to the built-in engine.
  Streaming shows only verified sentences. Loopback-only host check.
- Local reranker (`RERANKER=onnx`, `app/core/rerank.py`): pinned multilingual
  cross-encoder (mmarco-mMiniLMv2-L12), int8 ONNX per CPU, offline; reranks the
  top `RERANK_POOL`; one-way gate rescue at logit ≥ 0.
- `/api/status` names the local model and whether Ollama answers, plus the
  reranker.
- Eval: `eval/datasets/qa.jsonl` (215 questions: paraphrase, 8 languages,
  multi-fact; dev/held-out) and `eval/answers_local.py`.
- Setup script `--ai` / `--no-ai`.

## Unreleased — local meaning model

### Added
- Built-in meaning model (`app/core/semantic.py`): per-notebook LSA over
  sentence windows, fused as a third ranked list (`SEMANTIC_WEIGHT`), cached
  per notebook, retrained on growth/removal. No download.
- Query expansion (`QUERY_EXPANSION`) with an expansion rescue to
  `borderline` (`EXPANSION_RESCUE_FLOOR` 0.50); the gate still decides on the
  original words.
- Optional neural meaning model: `OnnxEmbedder` (`EMBEDDING_BACKEND=onnx`,
  `EMBEDDING_MODEL_DIR`), measured rescue floor 0.40 on the top-2 mean,
  meaning path in the local engine; `requirements-meaning.txt`.
- Setup script `--meaning-model` / `--no-meaning-model`: pinned, sha256-checked
  download, offline load check, reworded self-test questions.
- Eval: held-out paraphrase set, mixed all-documents notebook metrics.

### Fixed
- Local engine: a stem match that only falls inside a proper name is not
  evidence ("Comal Building" for a tutoring question).
- Query expansion never swaps in generic words ("materials" for "textbook").

## Unreleased — M6: Studio artifacts and study tools

### Added
- Studio artifacts as cancellable jobs: report (briefing, study guide, FAQ,
  timeline, blog post, custom), data table, mind map, flashcards, quiz. Only
  the selected sources are used (I1); an off-topic focus is refused by the
  gate before any LLM call (I5); every prompt carries the untrusted-data rule
  (I7). Items without a valid citation are dropped.
- LLM generation via JSON schema with deterministic offline generators as the
  fallback; pydantic validation; mind-map bounds (20–80 nodes, depth ≤ 4).
- Exports: md, docx, pdf (weasyprint or HTML fallback), csv plus a citations
  sheet, json, svg.
- Quiz grading (exact; short answers by `MODEL_JUDGE` or lexical fallback);
  per-user study progress with retake all/missed (migration 004).
- `stale` flag when the source set changes; notebook copy carries artifacts
  with remapped ids.
- Studio UI: generator cards, customise dialog, viewers for every type
  (collapsible, zoomable SVG mind map whose nodes ask the chat), flashcard and
  quiz study modes, downloads.
- Renderer harness: data table, study text, mind-map labels, detector
  self-tests (41 checks); Playwright Studio flow.


## Unreleased — M5: notebook UI

### Added
- Notebook UI at `/` (vanilla ES modules, no build step): home grid
  (create, rename, copy, delete); three panels for sources (add dialog for
  files/URL/YouTube/text, status, selection, label groups, metadata chips,
  viewer drawer with Source Guide), chat (streaming, `[n]` chips with hover
  cards, click-through to the highlighted span, unsupported-sentence styling,
  copy/save/regenerate/feedback, "Why this answer?", overview with suggested
  questions) and studio (jobs with cancel, notes board).
- Panels become tabs under 900 px; keyboard and ARIA support. Lighthouse
  accessibility 100, best practices 100.
- `tests/notebook_harness.js` (29 XSS/behaviour checks for the new
  renderers) and an optional Playwright smoke test.
- `GET /api/v2/notebooks/{nb}/jobs`.
- `docs/qa.md` manual QA checklist.

### Changed
- The original UI moved to `/classic`.


## Unreleased — M4: verifiable citations, persistent chat, streaming

### Added
- `[n]` passage citations (C1–C6): parser with hallucinated-marker removal,
  per-sentence support scoring (`SUPPORT_FLOOR=0.50`, calibrated by
  `scripts/measure_support.py`), weak and unsupported flags, quote excerpts,
  anchors (page, slide, timestamp, offsets, section).
- Persistent chats, messages and notes (migration 003); chats are private to
  their creator. Feedback, save-to-note (citations preserved), notes CRUD and
  convert-to-source.
- SSE streaming (`decision`, `rewrite`, `retrieval`, `token`, `citations`,
  `done`, `error`); refusals stream as `decision` + `done` with no LLM call.
- Per-notebook chat configuration (goal, style incl. `learning_guide`, length,
  language); the v1 presets become templates.
- Notebook overview job (summary plus suggested questions, `stale` flag).
- Eval: `citation_precision`, `citation_recall` and
  `unsupported_sentence_rate` (offline via a deterministic answerer).

### Changed
- Generation goes through the `LLMClient` abstraction.
- `/api/chat` (v1) returns cited passages when the answer has markers, else
  the passages shown (`citation_mode: "retrieved"`), plus the new citation
  fields. No legacy test changed.


## Unreleased — M3: retrieval quality

### Fixed
- Known defect #3: the gate read the fused rank-1 hit, so a dense-only top
  hit (BM25 0) could sink relevance. It now reads the strongest lexical hit
  among the top-k.
- Known defect #4: non-Latin questions produced no tokens. A Unicode tokenizer
  (NFKC, every script, CJK bigrams) replaces the ASCII one; ASCII behaviour is
  bit-identical.
- Known defect #5: follow-ups retrieved on the raw turn only. A deterministic
  follow-up planner condenses them (follow-ups answered 0.467 -> 0.944) while
  off-topic follow-ups are still refused.
- The sentence-transformers cache signature now includes the model name.
- Eval harness: the gate and injection steps now use the same calibrated
  settings as the app.

### Changed
- `RELEVANCE_FLOOR` default 0.40 -> 0.42, re-measured for the corrected gate:
  false accepts 0.188 -> 0.175 and false refusals 0.075 -> 0.062 against M0.
- `EMBEDDING_BACKEND` default `auto`: sentence-transformers
  (`EMBEDDING_MODEL`, default `BAAI/bge-small-en-v1.5`) if installed, else
  hashing.
- Search vectorised with NumPy and an inverted index: p95 285 ms -> 2.2 ms at
  10k chunks; 33 ms at 100k.
- `measure_scope.py` scores the same hit the gate reads.

### Added
- `calibrations` table (migration 002) and `scripts/measure_gate.py
  [--write]`; env > calibration > default. An uncalibrated semantic embedder
  runs with dense rescue off (measured: 0.36 would admit 64/80 off-topic
  questions under bge-small).
- `QUERY_REWRITE` (heuristic | llm | off), `MULTI_QUERY`, `RERANKER`
  (cross-encoder), `LONG_CONTEXT_TOKEN_BUDGET` (default 0, off).
- 10 more follow-up conversations, 7 of them off-topic, and a
  `followup_false_accept` metric.
- `tests/test_m3_retrieval.py`, including a NumPy-vs-Python equivalence test.

### Not met
- +15 points of recall@6 with a semantic embedder: measured +8.8 (ceiling +16
  on this dataset). See `docs/design/M3.md`.


## Unreleased — M2: anchored ingestion and new source types

### Added
- Anchored chunks: every chunk stores `start_char`/`end_char` into the stored
  extracted text (`text[start:end] == chunk`), plus `page` (PDF), `slide`
  (PPTX), `t_start_ms`/`t_end_ms` (audio, YouTube) and `section_path`
  (Markdown, DOCX, EPUB and HTML headings). Chunking decisions are unchanged
  (same words per chunk), so retrieval and every eval metric are identical.
- Structured extraction (`extract_doc`): PDF per-page text with offsets
  (no more inline `[page N]` markers), DOCX headings, Markdown headings.
- New source kinds: URL (SSRF-guarded fetch, optional trafilatura), YouTube
  transcripts, pasted text, audio (faster-whisper or an OpenAI-compatible
  STT endpoint), images (Tesseract OCR), scanned-PDF OCR fallback, PPTX
  (slides and speaker notes), EPUB, HTML. PPTX/EPUB/HTML need no extra package.
- Limits: `MAX_UPLOAD_MB=200`, `MAX_SOURCE_WORDS=500000`.
- Source Guides (summary with passage citations, topics, questions), as a job
  after each ingest: LLM map-reduce when configured, deterministic extractive
  fallback otherwise. Hallucinated citation markers are dropped.
- Auto-labels at 5 or more sources, written to metadata `label` (so they
  become facet chips); a label the user edited is never overwritten.
- `app/core/llm.py`: `LLMClient` protocol with Anthropic (default; structured
  JSON via `output_config.format`, streaming, server-side refusal fallback)
  and OpenAI-compatible (Ollama, vLLM, ...) implementations; per-task models.
- `GET .../sources/{id}/content?highlight=<chunk_id>` returns anchors.
- `requirements-extras.txt`; `hypothesis` dev dependency with property tests.

### Changed
- Default `MODEL` is now `claude-opus-5-5` (effort `medium`).
- Two legacy tests used `.png` as an example of an unsupported file type;
  images are now supported, so they use `.exe` instead. These are the only
  legacy-test adaptations.


## Unreleased — M1: SQLite storage, notebooks, originals, jobs

### Added
- SQLite storage (WAL, foreign keys) with a numbered-SQL migration runner
  (`app/core/db.py`, `app/migrations/001_initial.sql`). Vectors are stored as
  float32 BLOBs keyed by embedder signature.
- Notebooks: `NotebookStore` gives each notebook a private hybrid index, so
  IDF, coverage, facets and duplicate detection are per notebook by
  construction. `NotebookRegistry` creates, lists, updates, copies and deletes
  notebooks. A Default notebook always exists.
- Original uploads and extracted text are kept on disk per source.
- Durable background ingestion jobs (`app/core/jobs.py`): progress,
  cancellation at stage checkpoints, and re-queue of interrupted work on boot.
- One-time importer of a legacy `corpus.json` (v1 or v2) and `persona.json`
  into the Default notebook, with a timestamped backup of the old files.
- `/api/v2`: notebooks CRUD and copy; sources upload (multipart files or
  pasted text), list, get, content, original file, patch, delete; facets;
  notebook-scoped search (no LLM, no key); jobs get/cancel; `GET /me`.
- Settings: `SINGLE_USER_MODE`, `JOB_WORKERS`, `MAX_SOURCES_PER_NOTEBOOK`.
- `scripts/bench.py` (ingest throughput, search latency).
- Tests: `tests/test_m1_storage.py`, `tests/test_api_v2.py`. Invariant I2 now
  tests real notebook isolation.

### Changed
- The v1 `/api/*` routes are served by the Default notebook's SQLite store.
  No legacy test needed adapting.
- Per-upload ingest cost no longer grows with corpus size: about 3.4 ms per
  upload at 600 documents (hashing, 1024d), against about 310 ms with the JSON
  store.
- The eval harness builds its notebooks through the SQLite path; every metric
  is identical to the M0 baseline.


## Unreleased — M0: baseline and hygiene

### Fixed
- Frontend markdown/XSS and scroll harnesses failed under Node (`print` is not
  defined), which turned CI red whenever Node was present (2 failed, 265
  passed). The test bundlers now shim `print` for Node, and CI pins Node 20.
- README said the project is MIT; `LICENSE` is GPL-3.0. README now matches
  `LICENSE`.

### Changed
- `DENSE_RESCUE_FLOOR` default raised from 0.25 to 0.36. On the 160-question
  eval gate set, 0.25 rescued 5 off-topic and 0 answerable questions; 0.36
  cuts false accepts from 25.0% to 18.8% with no change in false refusals
  (`scripts/measure_rescue.py`, `docs/scope-tuning.md`). Raising this floor can
  only reduce the set of answered questions.

### Added
- `tests/test_invariants.py`: pins scope-gate invariants I1–I9 (filter before
  score, isolation, filtered coverage, unknown keys exclude, zero-token
  refusals, monotonic floor, injection handling, empty-scope vs no-corpus,
  key-free `/api/search`).
- `tests/fakes.py`: `FakeLLM`, a deterministic client that records calls.
- `eval/`: offline/live evaluation harness (`python -m eval.run --offline`),
  span-labelled datasets (retrieval, gate, follow-ups, answers, injection),
  metrics, and markdown report. Baseline in `eval/baseline.json` and
  `docs/eval-baseline.md`.
- CI step: offline eval fails the build on a >2-point regression or any
  injection-resistance failure.
- `docs/design/M0.md`.
- Three public-domain eval corpora in `examples/public_domain/` (US
  Constitution, Faraday's candle lecture I, Darwin ch. III), from Wikisource.
- Datasets at roadmap size: 125 retrieval questions (30 paraphrases, 15
  non-English), 160 gate questions (80/80), 15 follow-ups, 16 answer sets,
  12 injection cases. `tests/test_eval_datasets.py` checks every label against
  its source text.
- `scripts/measure_rescue.py`: rescue-floor sweep over the eval gate set.
