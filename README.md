# RAGShift

**Shrink your vector index up to 32x, and prove retrieval still works, on your own queries, with or without labels.**

Works on a config and a dataset, or directly on vectors exported from any embedding model
and any vector database: `ragshift shrink --vectors docs.npy --queries queries.npy`.

Embedding indexes are stored as float32: a 384-dimension vector costs 1,536 bytes, and
memory is usually what a vector database bills for. int8 codes are 4x smaller and binary
codes 32x, but whether *your* retrieval survives the compression depends on your model
and your data, and most teams have no relevance labels to check it with.

RAGShift runs your queries against the float32 index and every compressed variant, and
gives each one a verdict backed by a paired bootstrap confidence interval. The same
engine also checks any other pipeline change (a new embedding model, chunk size or
top-k) before it ships, and tells you which component caused a drop.

```text
$ ragshift shrink examples/shrink.yaml     # bge-small-en-v1.5 on BEIR SciFact
◆ RAGShift 0.3.0  ·  shrink
Index  6,642 vectors × 384 dims, float32 9.7 MB   300 questions, top 10
method                index   kept@10     ndcg@10 change (CI)    verdict
─────────────────────────────────────────────────────────────────────────
  float32            9.7 MB      1.00                       -   reference
★ binary+rescore   311.3 KB      0.96   -0.000 [-0.00, +0.00]      PASS
  binary           311.3 KB      0.59   -0.046 [-0.07, -0.02]     BLOCK
  int8               2.4 MB      0.99   -0.000 [-0.00, +0.00]      PASS
  float16            4.9 MB      1.00   +0.001 [+0.00, +0.00]      PASS
  dims:256           6.5 MB      0.74   -0.022 [-0.04, -0.01]      WARN
┌─ Recommendation ────────────────────────────────────────────────────────────────────────────────┐
│ Ship binary+rescore: 32x smaller  (9.7 MB → 311.3 KB)                                           │
│ kept 96% of the float32 top-10  ·  ndcg@10 -0.000 [-0.004, +0.003]                              │
│ int8 codes for re-scoring live on disk (2.7 MB total stored); memory holds only the bits.       │
│ At 100,000,000 vectors: 143.1 GB → 4.5 GB, saves $34.65/month at $0.25/GB-month                 │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Install

```bash
pip install ragshift                # core: runs the offline demo, no model downloads
pip install "ragshift[models]"      # + sentence-transformers for real embedding models
```

Python 3.11+. `ragshift doctor` checks the environment.

## Quick start

```bash
ragshift init --toy                 # offline demo config (toy corpus, hashing embedder)
ragshift shrink ragshift.yaml       # compress the index, verdict per method
ragshift shrink --vectors docs.npy --queries queries.npy   # or check vectors you already have
ragshift run ragshift.yaml          # is the candidate pipeline safe? who caused the drop?
```

On real data, `examples/shrink.yaml` shrinks a `bge-small-en-v1.5` index over BEIR
SciFact, and `ragshift init` writes a full migration config (mpnet → bge-small, chunk
256 → 512, top-k 10 → 5). Datasets and models download once and are cached.

## Shrink

```yaml
dataset:  {kind: jsonl, path: ./logged_queries}   # queries.jsonl + corpus.jsonl; qrels optional
baseline:
  chunker:   {strategy: sentence, size: 256, overlap: 32}
  embedder:  {model: BAAI/bge-small-en-v1.5}
  retriever: {kind: faiss, top_k: 10}
shrink:
  methods: [float16, int8, binary+rescore, binary, dims:256]
  min_agreement: 0.9          # keep at least 90% of the float32 top-k
  price_per_gb_month: 0.25    # optional: your price (0.25 is only an example)
  project_vectors: 100000000  # optional: index size at your real scale
```

| method | stored per vector | how it is searched |
|---|---|---|
| `float16` | 2 bytes / dim | float32 query x half-precision vectors |
| `int8` | 1 byte / dim | per-dimension min/max scale; float32 query x codes |
| `binary` | 1 bit / dim | float32 query x sign bits |
| `binary+rescore` | 1 bit / dim in memory, int8 on disk | binary shortlist of k x 10 chunks, re-scored with int8 |
| `dims:N` | first N dims, re-normalised | Matryoshka truncation; only for models trained for it |

Methods combine: `dims:256+int8`. Queries are never compressed (asymmetric search), which
loses less than quantizing both sides.

**Two checks per method.** Without labels, *agreement*: the share of the float32 top-k
the compressed index still returns, per question; its mean gets a paired bootstrap CI and
must stay above `min_agreement`. With labels (qrels), the labelled metric (nDCG@10 by
default) gets the same non-inferiority gate as a migration, and that verdict decides.
The recommendation is the smallest index that passes. Is agreement a good stand-in for
labels? ShrinkBench below measures exactly that.

### Bring your own vectors

Already have embeddings in Qdrant, pgvector, Pinecone, Weaviate or anywhere else, from
any model (OpenAI, Cohere, open-source)? Export them as a 2-D array and check them
directly: no model download, no dataset, no labels.

```python
import numpy as np

np.save("docs.npy", np.array(doc_vectors, dtype="float32"))  # (n_docs, dims), from your DB
np.save("queries.npy", np.array(query_vectors, dtype="float32"))  # vectors of real logged queries
```

```bash
ragshift shrink --vectors docs.npy --queries queries.npy           # add a ragshift.yaml for shrink/gate settings
```

Vectors are L2-normalised and compared by inner product (cosine). `.npy` and `.npz` are
read with `allow_pickle=False`. Without `--queries`, 500 documents stand in for questions
(never matching themselves); that checks the index but not your traffic, and the report
says so. The same SciFact vectors exported this way give the same call as the pipeline
mode: binary+rescore keeps 96% of the top 10, PASS.

## Migration check

```yaml
dataset: {kind: beir, name: scifact}      # or {kind: jsonl, path: ./my_data} or {kind: toy}
baseline:
  chunker:   {strategy: sentence, size: 256, overlap: 32}
  embedder:  {model: sentence-transformers/all-mpnet-base-v2}
  retriever: {kind: faiss, top_k: 10}     # faiss | bm25 | hybrid
candidate:                                # only what changes; the rest comes from the baseline
  chunker:   {size: 512, overlap: 64}
  embedder:  {model: BAAI/bge-small-en-v1.5}
  retriever: {top_k: 5}
gate: {metric: ndcg@10, margin: 0.02, confidence: 0.95}
```

`ragshift run` answers four questions:

| question | how |
|---|---|
| What will change? | label-free preview: questions whose top-k changes, mean overlap |
| Is the drop real? | paired bootstrap CI + non-inferiority verdict |
| Who caused it? | exact Shapley values over all 2^k mixes of old and new components, with pairwise interactions |
| What should we ship instead? | the cheapest mix that passes on tuning questions *and* on held-out questions |

## Verdicts and exit codes

Per question q, `d_q = new_q - old_q`. Resample questions with replacement (10,000 times,
fixed seed) for a CI `[L, U]`, and compute the minimum detectable effect
`MDE = (z_0.975 + z_0.8) * SD(d) / sqrt(n)`.

| verdict | rule | exit code (default) |
|---|---|---|
| PASS | `L >= -margin` | 0 |
| BLOCK | `U < -margin` | 1 |
| WARN | interval crosses `-margin`, `MDE <= margin` | 0 |
| INCONCLUSIVE | interval crosses `-margin`, `MDE > margin`: too few questions | 1 |

`shrink` exits 1 when no compression passes. Config errors and missing model support exit 2.

## Use in CI

As a GitHub Action; the report lands in the job summary and the job fails on the gate:

```yaml
- uses: actions/checkout@v4
- uses: ShivamSrivastava0/RAGShift@v0.3.0
  id: ragshift
  with:
    command: run              # or: shrink
    config: ragshift.yaml     # shrink can take vectors: docs.npy (and queries: queries.npy) instead
- run: echo "verdict ${{ steps.ragshift.outputs.verdict }}"
  if: always()
```

Outputs: `verdict` (PASS / WARN / BLOCK / INCONCLUSIVE, or the chosen shrink method),
`exit-code` and `report`. Inputs reach the shell only through environment variables.
Or with plain commands:

```yaml
- run: pip install "ragshift[models]"
- run: ragshift --quiet run ragshift.yaml --out ragshift-out   # fails the job on BLOCK / INCONCLUSIVE
- run: ragshift verify ragshift-out/proof.json
```

Every run writes `report.md` (paste into the pull request) and `proof.json`: config and
dataset hashes, seeds, per-question scores, intervals and the verdict, sealed with a
SHA-256 that `ragshift verify` recomputes. `--json` prints the proof to stdout for
scripts. Without a terminal, progress is one plain line per stage; `NO_COLOR` is honoured.

## Python API

```python
from ragshift import load_config, shrink, run

cfg = load_config("ragshift.yaml")
s = shrink(cfg)
print(s.chosen.spec, s.reduction)  # e.g. "binary+rescore", 0.031
r = run(cfg)
print(r.verdict, r.attribution.main_cause.component)

from ragshift import shrink_vectors  # vectors from any model or vector DB

v = shrink_vectors(doc_vectors, query_vectors)
print(v.chosen.spec if v.chosen else "keep float32")
```

## Measured results

All numbers below come from the commands shown, on a laptop CPU. Misses are published.

### ShrinkBench: does the label-free verdict make the right call?

`ragshift bench --suite shrink --dataset scifact,nfcorpus`. `bge-small-en-v1.5`
(384 dims), sentence chunks 256/32, top 10, nDCG@10 margin 0.02, min agreement 0.90,
re-scoring shortlist k x 10. `dims:N` truncates a model that was *not* trained for it, a
compression that should fail.

| dataset | method | index vs float32 | kept top-10 | label-free verdict | ndcg@10 change | CI | labelled verdict | same call |
|---|---|---|---|---|---|---|---|---|
| scifact | binary+rescore | 3.1% | 0.957 | PASS | -0.000 | [-0.004, +0.003] | PASS | yes |
| scifact | binary | 3.1% | 0.595 | BLOCK | -0.046 | [-0.068, -0.024] | BLOCK | yes |
| scifact | int8 | 25.0% | 0.995 | PASS | -0.000 | [-0.004, +0.003] | PASS | yes |
| scifact | dims:128 | 33.3% | 0.521 | BLOCK | -0.080 | [-0.106, -0.056] | BLOCK | yes |
| scifact | float16 | 50.0% | 0.998 | PASS | +0.001 | [+0.000, +0.003] | PASS | yes |
| scifact | dims:256 | 66.7% | 0.742 | BLOCK | -0.022 | [-0.036, -0.008] | WARN | yes |
| nfcorpus | binary+rescore | 3.1% | 0.920 | PASS | +0.001 | [-0.001, +0.003] | PASS | yes |
| nfcorpus | binary | 3.1% | 0.550 | BLOCK | -0.021 | [-0.031, -0.010] | WARN | yes |
| nfcorpus | int8 | 25.0% | 0.993 | PASS | +0.001 | [-0.000, +0.002] | PASS | yes |
| nfcorpus | dims:128 | 33.3% | 0.473 | BLOCK | -0.054 | [-0.068, -0.041] | BLOCK | yes |
| nfcorpus | float16 | 50.0% | 0.999 | PASS | -0.000 | [-0.000, +0.000] | PASS | yes |
| nfcorpus | dims:256 | 66.7% | 0.700 | BLOCK | -0.018 | [-0.025, -0.011] | WARN | yes |

Label-free and labelled verdicts made the same ship / don't-ship call in 12/12 cases; label-free said ship where labels said don't in 0.

What this shows:

- **32x smaller with no measurable loss, and no labels needed to see it.** binary+rescore
  cuts the in-memory index 32x; nDCG@10 moves by -0.000 (SciFact) and +0.001 (NFCorpus),
  and the label-free check reaches the same PASS. Plain binary at the same size loses up
  to 0.046.
- **The shortlist depth is what made the label-free check agree.** In 0.2.0 the binary
  shortlist was k x 4 = 40 chunks: binary+rescore kept only 88% (SciFact) and 82%
  (NFCorpus) of the top 10, so the label-free check said BLOCK while labels said PASS
  (10/12 agreement). A k x 10 shortlist keeps 96% and 92%. Measured on both datasets,
  shortlist k x 4 / x 10 / x 20: kept top-10 0.876 / 0.957 / 0.988 on SciFact and
  0.820 / 0.920 / 0.964 on NFCorpus, with nDCG@10 unchanged throughout. Caveat: the new
  default was chosen on these two datasets, so other data should confirm it.
- **The label-free check stays conservative.** It never said ship where labels said
  don't (0/12).
- **Truncating a non-Matryoshka model is caught**: `dims:128` and `dims:256` never pass.

### MigrationBench: planted faults with known causes

`ragshift bench --suite migration --dataset scifact` (12.3 min). Each fault sits next to a
harmless decoy change in another component, so blame has to pick the right one.

| scenario | planted in | metric | change | CI | verdict | expected | blamed | ok |
|---|---|---|---|---|---|---|---|---|
| query-prefix-removed | embedder | ndcg@10 | -0.016 | [-0.035, +0.003] | INCONCLUSIVE | BLOCK/WARN | embedder | **no** |
| chunk-size-unit | chunker | ndcg@10 | -0.051 | [-0.077, -0.026] | BLOCK | BLOCK/WARN | chunker | yes |
| top-k-cut | top_k | recall@10 | -0.124 | [-0.161, -0.089] | BLOCK | BLOCK/WARN | top_k | yes |
| weak-embedder | embedder | ndcg@10 | -0.198 | [-0.240, -0.157] | BLOCK | BLOCK | embedder | yes |
| no-op | none | ndcg@10 | +0.000 | [+0.000, +0.000] | PASS | PASS | - | yes |

Faults flagged: 3/4; right component blamed: 4/4; false alarms on no-op: 0/1

The forgotten `query: ` prefix on `e5-small-v2` costs 0.016 nDCG@10, less than the 0.02
allowed drop, and the CI still reaches past it, so the verdict is INCONCLUSIVE rather than
the expected BLOCK/WARN. It is counted as a miss here; note that INCONCLUSIVE fails a CI
gate by default (exit code 1), so this change would still have been stopped. The first
version of this bench planted the prefix fault on `bge-small-en-v1.5` (+0.005, no damage)
and used 64-token chunks (-0.003, no damage); both were replaced because they tested
nothing. See the changelog.

### A real migration: mpnet → bge-small on SciFact

The config from `ragshift init` (chunk 256 → 512, `all-mpnet-base-v2` → `bge-small-en-v1.5`,
top-k 10 → 5), 300 questions:

| | baseline | candidate |
|---|---|---|
| nDCG@10 | 0.656 | 0.682 (+0.027, 95% CI [-0.005, +0.059]) → **PASS** |
| index memory | 19.5 MB | 7.7 MB (-61%) |
| p95 latency | 56 ms | 17 ms (-69%) |

Shapley blame: the new embedder +0.053, top-k 10 → 5 -0.023, chunker -0.003. The change
passed overall while one part of it was quietly costing quality; the recommender keeps
top-k at 10 with the other two changes (held-out +0.045, CI [+0.006, +0.087], PASS).

## How it is built

- **Determinism.** Exact inner-product search in NumPy (the arithmetic of FAISS
  `IndexFlatIP`), scores rounded to 1e-6, ties broken by document id: shuffling the
  corpus changes nothing, which the no-op control checks. Documents score as their best
  chunk (MaxP), so chunk sizes stay comparable.
- **Content-addressed cache.** Search results are cached under a hash of their inputs,
  and embeddings under a hash of the exact text embedded, per model: a chunk two
  chunkers produce identically is embedded once, across setups and runs. No pickle.
- **Statistics shared across the run.** One resampling plan feeds the verdict, every
  Shapley interval and the recommender, so intervals are comparable.
- **Tests.** 91 tests run offline in seconds: the compression arithmetic (int8 error
  within half a step, binary scores equal `q . sign(v)`), Shapley axioms against brute
  force, the no-op control, cache safety, and the download guards.

Security: see [SECURITY.md](SECURITY.md). Changes: [CHANGELOG.md](CHANGELOG.md).

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## License

Apache-2.0. See [LICENSE](LICENSE).
