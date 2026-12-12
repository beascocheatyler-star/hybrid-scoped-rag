# Hybrid Scoped RAG in Rust

The Rust application runs on its own. It also supplies the ranking engine for the original notebook through an optional Python extension. Both entry points share the same Rust BM25, dense scoring and reciprocal rank fusion code in `rust/src/ranking.rs`.

## Start the Rust app

Install stable Rust with Cargo. Run this from the repository root. The first build downloads the dependencies pinned in `Cargo.lock`. The resulting executable includes the browser interface and two example documents. It can answer locally without Python, model downloads or an API key.

```sh
cargo run --release --locked -- --serve
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). Try **How much is overnight shipping?** and open the cited passage to see the exact table row. Uncheck the returns policy and ask again. The answer should disappear when its source is excluded.

To use a different port and your own UTF-8 text or Markdown files, pass the paths on the command line. The following command uses the included public-domain examples.

```sh
target/release/hsr --serve 8081 examples/public_domain/*.md
```

Each filename is its document ID. For duplicate filenames or metadata, supply a JSON array with `--corpus`. A minimal example follows.

```json
[
  {
    "id": "spring",
    "name": "Spring syllabus",
    "metadata": {"course": "CS 1428", "term": "spring"},
    "text": "The final exam is on Monday at 9 AM."
  },
  {
    "id": "fall",
    "name": "Fall syllabus",
    "metadata": {"course": "CS 1428", "term": "fall"},
    "text": "The final exam is on Friday at 2 PM."
  }
]
```

If you save that array as `courses.json`, this query should return Monday.

```sh
echo '{"question":"When is the final exam?","scope":{"term":"spring"}}' | target/release/hsr --corpus courses.json --jsonl
```

Without a mode, the executable reads one independent question per line. Use `--ask` for a single JSON result or `--jsonl` for batch evaluation. On Windows, the executable is `target\release\hsr.exe`.

```sh
target/release/hsr --ask "Who is the instructor?"
echo '{"question":"When is the final exam?","doc_ids":["syllabus"],"top_k":3}' | target/release/hsr --jsonl
```

## Query contract

The loopback server provides `GET /api/documents` and `POST /api/chat`. The POST body uses the same JSON as one input line to `--jsonl`.

| Field | Meaning |
| --- | --- |
| `question` | Required, 1–4096 characters after trimming. Aliases are `query` and `message`. |
| `doc_ids` | Optional list of exact IDs. Omitting the field selects all documents. An empty list matches none. `source_ids` is an alias. |
| `scope` | Optional metadata object. Keys are combined with AND, lists with OR. Supports `in`, `not_in`, `not`, `is`, `any`, `eq` and `ne`. Values are strings. Keys and values are case and whitespace normalized. A missing key fails positive tests and satisfies negated ones. |
| `top_k` | An integer from 1 to 100, default 6. |

Metadata and ID restrictions must both match. Responses contain the decision, matching document count, lexical relevance, answer, source citations and ranked passages. Offsets are zero-based Unicode character positions with an exclusive end. A refusal can include candidate passages for inspection. Only the citations support an answer.

The standalone server binds to 127.0.0.1 and holds the corpus in memory. Reload changed files by restarting the process. It is designed for a single local user. Source selection narrows a query, while the document list remains visible to the local user. The server has no accounts or persistent chat history.

## Run the existing notebook with Rust ranking

Use this path for SQLite notebooks, file extraction, source guides, multi-turn chat, the existing local answer writer, Studio, or optional model integrations. Python still manages those features, metadata selection, tokenization, expansion, the learned meaning model and gate policy. Rust caches an index snapshot, scores the original and expanded terms, ranks vectors, and fuses the ranked lists including the optional meaning channel. The snapshot is rebuilt on the next query after a content change. This trades extra resident memory for avoiding repeated vector transfers.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt "maturin>=1.7,<2"
maturin develop --release --locked --no-default-features --features python
HSR_RANKER=rust LLM_PROVIDER=local python run.py
```

Check `retrieval.ranker` at [http://localhost:8000/api/status](http://localhost:8000/api/status). A missing Rust module fails explicitly if Rust is requested. Set `HSR_RANKER=python` or leave it unset to use the reference implementation. Rebuild the extension after editing Rust.

## Verification

Run these checks at the repository root with the extension installed.

```sh
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked
cargo build --release --locked
python scripts/eval_rust.py
HSR_RANKER=python python -m pytest -q
HSR_RANKER=rust python -m pytest -q
HSR_RANKER=rust python -m eval.run --offline --check-baseline
```

The browser smoke tests use Playwright with a compatible Chromium. The optional multilingual model test requires the model files and dependencies documented in [Meaning model](meaning-model.md). Those tests skip when the prerequisites are absent.

### Measured behavior

These are offline measurements against the repository fixtures. The standalone binary uses its own chunk boundaries, local hashing vectors, scope gate and extractive answer writer. It has no trained LSA or ONNX model. Its input format and chat response differ from the notebook API.

| Measure | Standalone Rust | Notebook with Rust ranking |
| --- | ---: | ---: |
| Labeled span found in first six passages | 112/125 | 112/125 |
| Held-out paraphrase recall in first six | 22/24 | 23/24 |

On the 164 gate examples, the standalone app returned no quote on all 82 refusal cases and declined 11 of 82 answerable questions. On the separate fact set, its quotes contained 16 of 20 reference facts. All 176 citations across the evaluation runs matched the original text at the returned offsets. Exact source coordinates do not establish that the quote fully answers the question.

The notebook gate disagreed with 19 of the 164 labels, including 14 false accepts and 5 false refusals. This is the gate before answer writing. A borderline question can pass that gate and still be declined by the answer writer. The repository's offline regression check passed without changing the baseline, datasets or thresholds.

### Review findings and fixes

| Failure | Change and regression coverage |
| --- | --- |
| A separate document allowlist could be ignored when a filter was also supplied | Intersect both constraints before searching and planning. Test empty and conflicting selections. |
| Excluded source names and suggested questions could appear in greetings, prompts or refusals | Carry the filter through the answer path and filter document names and guide suggestions. Test both local replies and a stubbed model prompt. |
| Repeated tokens could produce a normalized BM25 score above one | Count distinct terms consistently before scoring and after expansion. Test both Python paths and native ranking. |
| A zero-weight lexical channel could return a hit or replace a dense result | Keep lexical evidence for gate calibration while disabling lexical ranking and anchoring when its weight is zero. |
| Expansion could remove the exact match before fusion | Recover the original anchor at its actual lexical rank and test a one-candidate cutoff. |
| The NumPy cutoff could change tied results and discard lexical evidence for dense hits | Apply stable ordering before truncation and preserve the full lexical signal for calibration. |
| A rescue floor of one could admit a perfect similarity | Treat one as the documented off switch for both rescue signals. |
| Repeated paragraphs could point citations to the wrong occurrence | Count source characters once and apply overlap explicitly. |
| A streamed refusal could run the query plan twice | Construct the refusal once for the decision and final events. |
| A short embedding batch could leave partially indexed chunks | Validate vector count before assigning the batch. |

See `tests/test_retrieval_regressions.py`, `tests/test_native_ranker.py` and `rust/tests/offline.rs` for executable examples. The Rust lexicon files are checked against the Python vocabulary. The original license remains in effect.
