# RAGShift

[![CI](https://github.com/ShivamSrivastava0/RAGShift/actions/workflows/ci.yml/badge.svg)](https://github.com/ShivamSrivastava0/RAGShift/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ragshift)](https://pypi.org/project/ragshift/)
[![Python](https://img.shields.io/pypi/pyversions/ragshift)](https://pypi.org/project/ragshift/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Stop guessing your RAG settings.** RAGShift tries embedding models, chunk sizes,
retrievers, top-k and vector compression on your own questions, picks the best setup
that holds up on questions it never saw, and builds it as an index you can search. Every
number comes with a confidence interval and a proof file.

```bash
pip install "ragshift[models,speed]"
ragshift tune ragshift.yaml                    # try every combination, keep the best that holds up
ragshift build tuned.yaml                      # write the winner as a searchable index
ragshift search ragshift-index "how do I reset my password?"
```

| command | the question it answers |
|---|---|
| [`tune`](#tune-find-the-best-setup) | What is the best retrieval setup for **my** data? |
| [`build` / `search`](#build-and-search) | Give me that setup as an index my app can query. |
| [`shrink`](#shrink-compress-the-index) | How small can the index get before search gets worse? Works without labels. |
| [`run`](#run-check-a-pipeline-change) | Is this change safe to ship, and which component caused a drop? Runs in CI. |

![ragshift shrink on BEIR FiQA](https://raw.githubusercontent.com/ShivamSrivastava0/RAGShift/main/docs/shrink.png)

That is `shrink` with `bge-small-en-v1.5` over BEIR FiQA (66,174 vectors, 648 questions).
Binary codes with re-scoring take 3% of the memory, search 10-13x faster and lose 0.004
nDCG@10. The same compression on `e5-small-v2` loses 0.089. What is safe depends on your
model and your data, so RAGShift measures it instead of guessing.

**Why trust it?** Settings are picked on one half of your questions and confirmed on the
other half, so a lucky winner cannot sneak through. On five public benchmarks, tune found
setups with 18-36x smaller indexes that passed that check in 14 of 15 runs (measurably
better in 7), and kept the default in the one run where its pick did not hold up. The
label-free check made the same ship / don't-ship call as human relevance labels in 76 of
78 cases and never said ship when labels said no. Misses are published next to the hits
in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Contents

- [Install](#install)
- [Tune: find the best setup](#tune-find-the-best-setup)
- [Build and search](#build-and-search)
- [Shrink: compress the index](#shrink-compress-the-index)
- [Bring your own vectors](#bring-your-own-vectors)
- [Run: check a pipeline change](#run-check-a-pipeline-change)
- [Use in CI](#use-in-ci)
- [Measured results](#measured-results)
- [What RAGShift claims, and what it does not](#what-ragshift-claims-and-what-it-does-not)
- [How it works](#how-it-works)

## Install

```bash
pip install ragshift                    # core, enough for the offline demo
pip install "ragshift[models]"          # + sentence-transformers, for real embedding models
pip install "ragshift[speed]"           # + FAISS, to time each method's search
```

Python 3.11 or newer. `ragshift doctor` checks the setup, including whether your GPU is
used. Embedding the corpus is the slow part. On a laptop CPU (i7-13650HX), bge-small
embeds 15 to 17 chunks a second; the same laptop's RTX 4050 does about 215, with the same
vectors. Embeddings are cached per exact text, so nothing is embedded twice, and
`shrink --vectors` skips embedding altogether.

Try it offline in a few seconds:

```bash
ragshift init --toy          # demo config: built-in corpus, hashing embedder, no downloads
ragshift tune ragshift.yaml
ragshift shrink ragshift.yaml
ragshift run ragshift.yaml
```

## Tune: find the best setup

List the options you want to try. Each list is optional; an empty one keeps your
current value.

```yaml
# ragshift.yaml
dataset:  {kind: jsonl, path: ./my_data}       # corpus.jsonl + queries.jsonl + qrels.tsv
baseline:                                      # what you run today
  chunker:   {strategy: sentence, size: 256, overlap: 32}
  embedder:  {model: BAAI/bge-small-en-v1.5}
  retriever: {kind: faiss, top_k: 10}
tune:
  embedders:   [{model: BAAI/bge-small-en-v1.5}, {model: BAAI/bge-base-en-v1.5}]
  chunkers:    [{size: 256, overlap: 32}, {size: 512, overlap: 64}]
  retrievers:  [{kind: faiss}, {kind: hybrid}, {kind: bm25}]
  top_k:       [5, 10]
  compression: [float32, int8, binary+rescore]
```

```bash
ragshift tune ragshift.yaml
```

RAGShift builds every combination (here 2 x 2 x 3 x 2 x 3, with duplicates such as
compressed BM25 removed) and scores each one per question. Each model embeds each chunk
set once, whatever the number of setups. Then:

1. Your questions are split in two with a fixed seed. Choosing only looks at the first
   half.
2. Every setup that is not measurably worse than the best one (its bootstrap interval
   against the best stays above `-margin`) is "as good as the best". The smallest index
   among them is the pick.
3. The pick is checked once against your current setup on the second half, questions it
   never saw. It is recommended only if that check passes; otherwise you keep what you
   have. The report also shows the pick's score on both halves, so you can see how much
   picking the top of many tries flattered it.

You get `report.md`, a `proof.json` that `ragshift verify` can check, and `tuned.yaml`:
your config with the winning setup as the baseline, ready for `ragshift build`. Tuning
needs relevance labels (qrels): picking "the best" needs a quality score. Without
labels, use `shrink` and `run`, which compare against what you have.

## Build and search

```bash
ragshift build tuned.yaml --out my-index      # or any ragshift.yaml; builds its baseline
ragshift search my-index "how do volcanoes erupt?" -k 5
```

```python
from ragshift import Index

index = Index.load("my-index")
for hit in index.search("how do volcanoes erupt?", k=5):
    print(hit.doc_id, round(hit.score, 3), hit.text)  # text: the best-matching chunk
```

The index folder holds plain files: `chunks.jsonl`, `vectors.npz` (compressed:
float16, int8 codes or sign bits) and `manifest.json` with the pipeline, the model's
exact commit and a SHA-256 of every file, checked on load. Nothing is pickled. Search
runs the same code that tune and shrink measured, so it returns exactly the rankings
those numbers came from; a test checks this for every retriever and compression. Pass
the hits' text to the LLM of your choice.

## Shrink: compress the index

```yaml
# ragshift.yaml
dataset:  {kind: jsonl, path: ./my_data}      # corpus.jsonl + queries.jsonl, qrels optional
baseline:
  chunker:   {strategy: sentence, size: 256, overlap: 32}
  embedder:  {model: BAAI/bge-small-en-v1.5}
  retriever: {kind: faiss, top_k: 10}
shrink:
  methods: [float16, int8, binary+rescore, binary, dims:256]
  min_agreement: 0.9           # keep at least 90% of the float32 top 10
  price_per_gb_month: 0.25     # optional: your price per GB-month (0.25 is an example)
  project_vectors: 100000000   # optional: your real index size, for the projection
```

```bash
ragshift shrink ragshift.yaml
```

| method | stored per vector | how it is searched |
|---|---|---|
| `float16` | 2 bytes per dimension | float32 query against half-precision vectors |
| `int8` | 1 byte per dimension | per-dimension min/max scale, float32 query against the codes |
| `binary` | 1 bit per dimension | Hamming distance between query bits and document bits |
| `binary+rescore` | 1 bit in memory, int8 on disk | Hamming shortlist of 30 x top-k, re-scored with the float32 query |
| `dims:N` | first N dimensions | Matryoshka truncation, only for models trained for it |

Parts combine, as in `dims:256+int8`. Binary search turns the query into bits too, the
way FAISS `IndexBinaryFlat` and most vector databases do it, because that is what makes
it fast; RAGShift measures the version you would actually run.

Each method gets two checks:

- **Without labels, agreement:** the share of the float32 top 10 that the compressed
  index still returns, averaged over your questions, with a bootstrap confidence
  interval. It has to stay above `min_agreement`. You only need queries, not labels, so
  this works on real logged traffic.
- **With labels, quality:** nDCG@10 (or the metric you pick) compared with float32 on the
  same questions. When labels exist, this verdict decides.

The recommendation is the smallest index that passes. With FAISS installed, indexes of
20,000+ vectors also get a speed column.

## Bring your own vectors

If your embeddings already live in Qdrant, pgvector, Pinecone, Weaviate or anywhere else,
from any model (OpenAI, Cohere, open source), export them and check them directly. No
model download, no dataset, no labels.

```python
import numpy as np

np.save("docs.npy", np.asarray(doc_vectors, dtype="float32"))  # (n_docs, dims)
np.save("queries.npy", np.asarray(query_vectors, dtype="float32"))  # real logged queries
```

```bash
ragshift shrink --vectors docs.npy --queries queries.npy
```

Vectors are compared by cosine similarity. Files are read with `allow_pickle=False`.
Without `--queries`, 500 documents stand in for queries; that tests the index but not
your traffic, and the report says so. Exporting the SciFact vectors this way gives the
same answer as the full pipeline.

From Python:

```python
from ragshift import shrink_vectors

result = shrink_vectors(doc_vectors, query_vectors)
print(result.chosen.spec if result.chosen else "keep float32")
```

## Run: check a pipeline change

```yaml
dataset: {kind: beir, name: scifact}
baseline:
  chunker:   {strategy: sentence, size: 256, overlap: 32}
  embedder:  {model: sentence-transformers/all-mpnet-base-v2}
  retriever: {kind: faiss, top_k: 10}       # faiss, bm25 or hybrid
candidate:                                  # only what changes
  chunker:   {size: 512, overlap: 64}
  embedder:  {model: BAAI/bge-small-en-v1.5}
  retriever: {top_k: 5}
gate: {metric: ndcg@10, margin: 0.02}
```

```bash
ragshift run ragshift.yaml
```

| question | how RAGShift answers it |
|---|---|
| What will change? | a label-free preview: how many questions get a different top-k |
| Is the drop real? | a paired bootstrap interval on the per-question change, and a verdict |
| Which change caused it? | exact Shapley values over every mix of old and new components |
| What should we ship instead? | the cheapest mix that passes on tuning questions and again on held-out ones |

It also warns when chunks are longer than the embedding model can read: the model then
sees only the start of each, and nothing else would tell you.

### Verdicts

For each question, d = new score - old score. Resampling the questions 10,000 times
(fixed seed) gives a 95% interval [L, U] for the mean of d. The minimum detectable effect
is `MDE = 2.8 x SD(d) / sqrt(n)`.

| verdict | rule | meaning | exit code |
|---|---|---|---|
| PASS | L >= -margin | within the allowed drop | 0 |
| BLOCK | U < -margin | worse than allowed | 1 |
| WARN | interval crosses -margin, MDE <= margin | borderline, a person decides | 0 |
| INCONCLUSIVE | interval crosses -margin, MDE > margin | too few questions to tell | 1 |

`shrink` exits 1 when no compression passes. Config and data errors exit 2.

## Use in CI

```yaml
- uses: actions/checkout@v4
- uses: ShivamSrivastava0/RAGShift@v0.5.0
  id: ragshift
  with:
    command: run              # or shrink, or tune
    config: ragshift.yaml     # shrink can take vectors: docs.npy (and queries:) instead
```

The report goes to the job summary, the job fails when the gate fails, and the step
outputs `verdict`, `exit-code` and `report`. Without the action:

```yaml
- run: pip install "ragshift[models]"
- run: ragshift --quiet run ragshift.yaml --out ragshift-out
- run: ragshift verify ragshift-out/proof.json
```

Every run writes `report.md`, ready to paste into a pull request, and `proof.json` with
the config, dataset fingerprint, seeds, per-question scores, intervals, library versions
and each model's exact Hugging Face commit. `ragshift verify` recomputes its SHA-256 to
show whether it was edited. `--json` prints the proof to stdout.

## Measured results

Every number here comes from a command you can run. Full tables, including the cases
that went wrong, are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Does the tuned pick hold up?

TuneBench starts from a common default (bge-small, 256-token chunks, dense search,
float32) and tunes 38 setups on five BEIR datasets, each with three question splits:

```bash
ragshift bench --suite tune --dataset scifact,nfcorpus,arguana,scidocs,fiqa
```

| | result |
|---|---|
| tunes that switched | 14 / 15, every one passing the held-out check |
| held-out improvement entirely above zero | 7 / 15 |
| index size of the chosen setup | 18-36x smaller than the default |
| mean held-out change in nDCG@10 | +0.015 |
| mean regret against the hindsight best | 0.004 |
| picks that failed the held-out check | 1 (FiQA), so the default was kept |

Much smaller, no worse within the 0.02 margin and often better, confirmed on questions
the choice never saw. The per-split
table, including the miss, is in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#tunebench-does-the-tuned-pick-hold-up-on-questions-it-never-saw).

### Is the label-free check right?

Most teams have no relevance labels, so the useful question is whether the label-free
verdict makes the same ship / don't-ship call that labels would. ShrinkBench runs both on
BEIR datasets that do have labels and counts:

```bash
ragshift bench --suite shrink --embedder BAAI/bge-small-en-v1.5,intfloat/e5-small-v2     --dataset scifact,nfcorpus,arguana,scidocs,fiqa
```

| model | datasets | same call | said ship when labels said no |
|---|---|---|---|
| bge-small-en-v1.5 | 5 | 28 / 30 | 0 |
| e5-small-v2 | 5 | 30 / 30 | 0 |
| bge-base-en-v1.5 | 3 | 18 / 18 | 0 |
| **all** | | **76 / 78** | **0** |

On the three datasets never used to choose a default (ArguAna, SCIDOCS, FiQA): 40 / 42.
Both misses are cautious ones: `dims:256` on bge-small lost 0.010 and 0.013 nDCG@10,
inside the 0.02 margin, while only 77-85% of the top 10 survived, so the label-free check
said BLOCK. It has never said ship when labels said no.

What binary+rescore (32x smaller in memory) does to nDCG@10:

| model | SciFact | NFCorpus | ArguAna | SCIDOCS | FiQA |
|---|---|---|---|---|---|
| bge-small-en-v1.5 | -0.006 | +0.001 | -0.001 | -0.000 | -0.004 |
| bge-base-en-v1.5 | +0.000 | +0.000 | +0.000 | | |
| e5-small-v2 | **-0.050** | -0.018 | **-0.030** | -0.024 | **-0.089** |

Same compression, same data, different model, and a different answer. The label-free
check got every one of those right.

### Speed

`ragshift bench --suite speed`, FAISS exact search, one thread, top 10, 384 dimensions:

| vectors | float32 | float16 | int8 | binary+rescore | binary |
|---|---|---|---|---|---|
| 100,000 | 7.6 ms | 37.2 ms | 26.8 ms | **0.52 ms (15x)** | 0.28 ms (27x) |
| 1,000,000 | 79.2 ms | 383 ms | 273 ms | **4.4 ms (18x)** | 4.5 ms (18x) |

On real indexes in the ShrinkBench run, binary+rescore searched 9x faster on SCIDOCS
(29k vectors) and 10-13x on FiQA (66k); laptop timings vary a little from run to run. float16 and int8 were 3-6x *slower* than float32
in FAISS exact search: smaller is not automatically faster, so RAGShift measures it.

### Planted faults

`ragshift bench --suite migration --dataset scifact` plants four known faults, each next
to a harmless decoy change in another component, plus a no-op control:

| fault | change in nDCG@10 (or recall) | verdict | blamed |
|---|---|---|---|
| chunk size meant in tokens, read as words | -0.051 | BLOCK | chunker |
| top-k cut from 10 to 3 | -0.124 recall@10 | BLOCK | top_k |
| a much weaker embedding model | -0.198 | BLOCK | embedder |
| `query: ` prefix dropped from e5-small-v2 | -0.016 [-0.035, +0.003] | INCONCLUSIVE | none named |
| nothing changed (control) | +0.000 | PASS | none |

Three of four faults were caught and blamed correctly, with no false alarm. The missed
prefix fault is smaller than the 0.02 allowed drop and its interval includes zero, so
RAGShift says it cannot tell rather than guess, and names no cause. INCONCLUSIVE still
fails a CI gate by default, so this change would not have shipped unnoticed.

## What RAGShift claims, and what it does not

- Every number is computed from your data in the run that prints it. Sizes count vector
  storage only: IDs, metadata and index structures such as an HNSW graph come on top and
  do not shrink. Speeds are relative and measured on one machine. Dollar figures use the
  price you set.
- A verdict is about the questions you gave it: a 95% interval for the average change,
  not a promise about queries unlike them. Too few questions gives INCONCLUSIVE, not a
  guess.
- A component is called the main cause of a drop only when its interval excludes zero.
- Agreement measures how much of the float32 top-k survives, not whether results are
  relevant. ShrinkBench measures how often it makes the same call as labels.
- `ragshift verify` detects edits to a proof. It is a checksum, not a signature.

## How it works

- **Deterministic.** Exact inner-product search in NumPy (the same arithmetic as FAISS
  `IndexFlatIP`), scores rounded to 1e-6, ties broken by document id. Shuffling the
  corpus changes nothing. A document scores as its best chunk, so chunk sizes compare
  fairly.
- **Cached by content.** Search results are stored under a hash of their inputs, and
  embeddings under a hash of the exact text, per model. Changing only top-k reuses the
  search; a chunk two chunkers produce identically is embedded once. Nothing is pickled.
- **One resampling plan per run.** The verdict, every Shapley interval and the
  recommender use the same bootstrap samples, so their intervals are comparable.
- **Tested.** 136 tests run offline in seconds: the compression arithmetic, Hamming
  scores, Shapley axioms against brute force, the no-op control, cache safety, the
  download guards, built indexes returning exactly the measured rankings, and the
  claims the report is allowed to make.

[SECURITY.md](SECURITY.md) lists the threat model. [CHANGELOG.md](CHANGELOG.md) lists every
change, including the ones that corrected earlier numbers.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## License

Apache-2.0. See [LICENSE](LICENSE).
