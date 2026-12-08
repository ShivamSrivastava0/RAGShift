# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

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
