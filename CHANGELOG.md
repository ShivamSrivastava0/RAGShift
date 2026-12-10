# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.5.0] - 2026-12-10

RAGShift now finds the best setup and builds it, not only checks the one you have.

### Added
- `ragshift tune`: tries every combination of the embedding models, chunkers,
  retrievers (dense, BM25, hybrid), top-k values and compression methods listed under
  `tune:`. Picks the smallest index that is not measurably worse than the best setup on
  half of the questions, then checks that pick once against the current setup on the
  other half. Recommends switching only when that held-out check passes. Writes
  report.md, proof.json (verifiable with `ragshift verify`) and `tuned.yaml`. Needs
  relevance labels. Every model embeds each chunk set once, however many setups use it.
- `ragshift build`: writes a pipeline as an index folder (chunks.jsonl, compressed
  vectors.npz, manifest.json with the model commit and a SHA-256 per file). No pickles;
  file hashes are checked on load.
- `ragshift search` and `ragshift.Index`: `Index.load(folder).search("question", k=5)`
  returns document ids, scores and the best-matching chunk. Returns exactly the rankings
  tune and shrink measured (tested for every retriever and compression).
- `ragshift bench --suite tune` (TuneBench): does the pick hold up on held-out
  questions, how much did picking flatter it, and how far is it from the hindsight best.
- The GitHub Action takes `command: tune`.
- `ragshift init` writes a `tune:` section; the toy demo tunes offline.

## [0.4.0] - 2026-12-09

### Added
- Search speed per compression method: with FAISS installed (`ragshift[speed]`),
  `shrink` times float32 and every method on the same vectors (exact search, one
  thread, median of single queries) and shows a `speed` column; also in report.md and
  proof.json. Indexes under 20,000 vectors are not timed (overhead dominates).
- `ragshift bench --suite speed`: search time per method at 100k and 1M vectors.
- ShrinkBench takes several models (`--embedder a,b`), records index size and speed,
  and reports held-out datasets (not used to choose defaults) separately.
- ShrinkBench results on 3 models and 5 BEIR datasets (78 cases): the label-free
  verdict made the same call as labels in 76, and never said ship when labels said no.
  Full tables in `docs/BENCHMARKS.md`.
- `examples/shrink-fiqa.yaml` (66k vectors, so the speed column fills in) and
  `docs/make_screenshots.py`, which regenerates the README screenshot from a real run.
- Python 3.14 is tested in CI.

### Changed
- Binary search is now symmetric (Hamming distance between query and document bits),
  as FAISS `IndexBinaryFlat` and most vector databases' binary quantization do. This is
  the version that is fast, so quality and speed now describe the same algorithm; the
  previous asymmetric scoring was more optimistic than what those systems return.
- `shrink.rescore_multiplier` default 10 → 30: a Hamming shortlist needs more depth
  (SciFact / NFCorpus with bge-small: x10 kept 0.875 / 0.821 of the float32 top 10,
  x30 keeps 0.957 / 0.927).

### Trust and integrity (full source audit)
- Blame: a component is called the "main cause" only when its confidence interval
  excludes zero; otherwise the report says no component's effect is distinguishable from
  noise (before, the largest share was always named, even when it was noise).
- Size ratios use one decimal below 10x (dims:256 is 1.5x smaller, was shown as "2x").
- Shrink sizes are labelled as vector storage only: IDs, metadata and graph structures
  (HNSW) are not included and do not shrink. Projections say "in memory" and add the
  int8 codes binary+rescore keeps on disk; savings say "of memory".
- An unpriced model's embedding cost reads "not priced" instead of "$0.0000".
- Latency is labelled for what it is: this machine, query embedding plus RAGShift's
  exact search, for comparing setups (not databases).
- `run` reports chunks longer than the embedding model's token limit (counted with the
  model's own tokenizer); the model silently reads only their start.
- Proofs record the environment (Python, platform, numpy, torch, transformers,
  sentence-transformers, FAISS versions) and the exact Hugging Face commit of each
  model's weights (read offline from the hub cache). `embedder.revision` pins a model
  to a commit, tag or branch, and is part of the cache identity when set.
- BEIR datasets unpack into a staging folder and move into place in one step: an
  interrupted download can no longer leave a partial corpus that later runs would use.
- JSONL datasets: missing or duplicate ids and malformed lines are errors naming the file
  and line (before, a missing id became "None" and duplicates silently overwrote).
- A cached vector store whose keys and vectors disagree in length is ignored, never
  half-used. `ragshift verify` handles malformed files without crashing.
- Dataset and network errors print a short message (exit 2) instead of a traceback.
- `ragshift doctor` shows whether FAISS (speed measurement) is installed.

### Faster and quieter
- Embedding sorts all texts by length before batching (was per 256-text slice), so
  batches pad less: 8% faster on NFCorpus (mixed lengths), no change on SciFact (chunks
  mostly full). Vectors match the unsorted ones to 2e-7.
- `ragshift doctor` and the embedding progress line show the device. When an NVIDIA GPU
  is present but PyTorch is a CPU-only build, doctor says so: on a CPU, embedding is
  bound by the model's arithmetic (15 to 17 chunks/s for bge-small on a 13th-gen
  laptop i7), and a GPU is the way to go faster without changing the model.
- Models load from the local Hugging Face cache first: no network check per run once a
  model is downloaded. Weight-loading progress bars and hub notices are hidden; a
  "Loading <model>" step shows instead.

### Fixed
- Error panels and `ragshift doctor` dropped bracketed text such as `ragshift[models]`
  (read as Rich markup).
- `dims:N` on vectors with N or fewer dimensions truncated nothing yet was listed as a
  passing compression. It is now skipped with a note; if no method is left, the run
  stops with a config error instead of reporting "no compression passed".
- Error messages name the real source: the config file's own name (not always
  "ragshift.yaml"), or `--methods` when the typo is on the command line. A missing
  config file suggests `ragshift init`.

## [0.3.0] - 2026-12-09

### Added
- Bring your own vectors: `ragshift shrink --vectors docs.npy [--queries queries.npy]`
  and `ragshift.shrink_vectors(doc_vectors, query_vectors)` run the label-free shrink
  check on embeddings exported from any model or vector database. No model download,
  dataset or labels. `.npy`/`.npz` only, loaded with `allow_pickle=False`; NaN, shape
  and dimension mismatches are clear errors. Without query vectors, sampled documents
  stand in for questions (excluding themselves) and the report says so.
- GitHub Action (`action.yml`): runs `run` or `shrink`, writes the report to the job
  summary, exposes `verdict`, `exit-code` and `report` outputs, and fails the job on the
  gate. Inputs reach the shell only through environment variables.
- Proofs record `source` (`pipeline` or `vectors`); vector proofs store only the gate and
  shrink settings that were used.

### Changed
- `shrink.rescore_multiplier` default 4 → 10 (binary shortlist of k x 10). On SciFact and
  NFCorpus this raises binary+rescore's kept top-10 from 0.876 / 0.820 to 0.957 / 0.920
  with nDCG@10 unchanged, so the label-free check now reaches the labelled call in 12/12
  ShrinkBench cases (was 10/12), still with no false ships.
- float16 and int8 indexes are widened to float32 one block at a time, bounding memory on
  large corpora.

## [0.2.0] - 2026-12-09

### Added
- `ragshift.shrink.methods`: float16, int8 (per-dimension affine), binary, binary with
  int8 re-scoring, and Matryoshka dimension truncation, combinable as specs such as
  `dims:256+int8`. Asymmetric search (float32 queries against stored codes).
- `CompressedDenseRetriever`: a drop-in dense retriever over compressed vectors.
- `ragshift.shrink()`: compresses the baseline's index with each method and gives a
  label-free agreement verdict (share of the float32 top-k kept, paired bootstrap,
  non-inferiority) plus the labelled verdict when qrels exist; recommends the smallest
  index that passes, with $/month savings and size projections. Configured under
  `shrink:` in `ragshift.yaml`; a shrink-only config needs no `candidate`.
- New CLI experience: live spinners and progress bars per stage and embedding job,
  verdict badges, Shapley blame as diverging bars, index-size bars for shrink. Falls back
  to plain one-line-per-stage output in CI logs; `--quiet`, `--no-color` / `NO_COLOR`.
- `ragshift shrink` (`--methods` to override), `ragshift doctor`, `ragshift run --json`.
- Exit code 2 for missing model support, 130 on Ctrl-C (cached work is kept).
- `ragshift.progress.Reporter`: progress hooks for library users.
- Shrink writes `report.md` (PR-ready table, recommendation, method notes) and
  `proof.json` (per-question agreement and scores, intervals, settings, savings).
- `ragshift verify proof.json`: recomputes `proof_hash` to show whether a proof was
  edited after it was written (a checksum, not a signature).
- ShrinkBench (`ragshift bench --suite shrink`): runs the label-free and the labelled
  shrink verdicts side by side on BEIR datasets and counts how often they make the same
  ship / don't-ship call, including truncation of a non-Matryoshka model (should fail).

### Security
- Dataset names are validated as plain BEIR ids; downloads are capped (4 GB) along with
  the unpacked archive size (16 GB); network timeout; zip-slip check kept and tested.
- Download notices go to stderr so `--json` output stays valid.
- Ruff security rules (flake8-bandit) in lint; `pip-audit` of locked dependencies in CI;
  Dependabot; `SECURITY.md` with the threat model.

### Release
- CI on Linux (3.11-3.13), Windows and macOS; package build checked with `twine`.
- Release workflow: PyPI trusted publishing from version-matched tags, after tests.
- `py.typed`, PyPI classifiers and project URLs. Measured results in the README.

### Fixed
- MigrationBench: two planted faults did no measurable damage on SciFact (first run),
  so they did not test detection. The forgotten-prefix fault now uses `e5-small-v2`
  (trained with `query: ` prefixes) and the chunker fault is a size-unit mistake
  (16-word chunks). Earlier results stay published as measured.

### Changed
- Cache no longer uses `pickle`: results are JSON, arrays load with `allow_pickle=False`,
  and cache keys are validated so they can never name a path outside the cache.
- Embeddings are stored per model by the hash of the exact text embedded, so a chunk
  that two chunkers produce identically is embedded once. Query vectors are cached too.
- Local models are no longer loaded just to count tokens; tokenizer and Hugging Face
  symlink warnings are silenced.

## [0.1.0]

### Added
- Migration check: baseline vs candidate on the same questions, label-free preview,
  paired-bootstrap non-inferiority verdict (`PASS` / `WARN` / `BLOCK` / `INCONCLUSIVE`).
- Exact Shapley attribution over all 2^k mixed setups, with pairwise interactions.
- Recommender: cheapest setup that passes on tuning and held-out questions.
- Content-hash cache for chunks, embeddings and search results.
- `report.md` and `proof.json` outputs; CI exit codes.
- MigrationBench: planted faults with decoys and a no-op control.
