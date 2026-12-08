# RAGShift

**Cut RAG costs without breaking what works.**

Teams change their RAG pipelines all the time: a cheaper embedding model, a different
chunk size, a smaller top-k. Nothing crashes when quality drops, so answers silently get
worse. RAGShift is a Python library and CLI that checks a retrieval change *before* you
ship it. It runs the baseline, the candidate and every mix in between on the same
questions, then answers four questions:

| Question | How |
|---|---|
| **What will change?** | Label-free preview: how many questions get a different top-k (Jaccard overlap) |
| **Is the drop real?** | Paired bootstrap CI + non-inferiority verdict: `PASS`, `WARN`, `BLOCK`, `INCONCLUSIVE` |
| **Who caused it?** | Exact Shapley values over the 2^k mixed setups, plus pairwise interaction terms |
| **What should we ship instead?** | The cheapest setup that passes on tuning *and* held-out questions |

## Quick start

```bash
pip install ragshift                # core: runs the toy demo, no downloads
pip install "ragshift[models]"      # + sentence-transformers for real models

ragshift init --toy                 # offline demo config
ragshift run ragshift.yaml
```

For a real comparison on BEIR SciFact (downloads the dataset and models once):

```bash
ragshift init                       # starter config: mpnet -> bge-small, chunk 256 -> 512, top_k 10 -> 5
ragshift preview ragshift.yaml      # label-free preview
ragshift run ragshift.yaml          # full check; exit code 1 on BLOCK / INCONCLUSIVE
```

## Config

```yaml
dataset: {kind: beir, name: scifact}      # or {kind: jsonl, path: ./my_data} or {kind: toy}
baseline:
  chunker:   {strategy: sentence, size: 256, overlap: 32}
  embedder:  {model: sentence-transformers/all-mpnet-base-v2}
  retriever: {kind: faiss, top_k: 10}     # faiss | bm25 | hybrid
candidate:                                # only what changes; the rest comes from the baseline
  chunker:   {size: 512, overlap: 64}
  embedder:  {model: BAAI/bge-small-en-v1.5, query_prefix: auto}
  retriever: {top_k: 5}
gate: {metric: ndcg@10, margin: 0.02, confidence: 0.95}
costs: {prices_per_million_tokens: {}}    # empty = local models, cost 0
recommend: {split_seed: 7, held_out: 0.5}
```

A JSONL dataset is a folder in BEIR layout: `corpus.jsonl` (`_id`, `title`, `text`),
`queries.jsonl` (`_id`, `text`) and `qrels.tsv` or `qrels/test.tsv`
(`query-id`, `corpus-id`, `score`). `preview` works without qrels; `run` needs them.

## How it works

1. **Configure**: Pydantic validates `ragshift.yaml`, so a typo fails immediately.
2. **Preview**: retrieval only, no labels. Identical ranked lists mean a zero score
   difference for any label-based metric, so this bounds how many questions can move.
3. **Shadow**: with k changed components, build all 2^k setups. A content-hash cache
   stores chunks, embeddings, indexes and results under a hash of their inputs: changing
   only top-k reuses the search, changing only the embedder reuses the chunks.
4. **Prove**: per-question differences `d_q = candidate_q - baseline_q`, a paired
   bootstrap CI `[L, U]`, and the minimum detectable effect `MDE ≈ 2.8 · SD(d) / √n`.

   | Verdict | Rule |
   |---|---|
   | PASS | `L >= -margin` |
   | BLOCK | `U < -margin` |
   | WARN | interval crosses `-margin`, `MDE <= margin` |
   | INCONCLUSIVE | interval crosses `-margin`, `MDE > margin` |

5. **Attribute**: exact Shapley values (efficiency, symmetry, null player), computed
   per question and bootstrapped for CIs, plus interactions `v(i,j) - v(i) - v(j) + v(∅)`.
6. **Recommend**: split questions (fixed seed) into tuning and held-out halves; rank
   setups that pass on tuning by cost; recommend the first that also passes held-out.
7. **Report**: `report.md` (paste into a PR) and `proof.json` (config and dataset hashes,
   seeds, per-question scores, intervals, verdict) under `.ragshift/runs/<timestamp>/`.

Design choices: retrieval only in v1 (free, deterministic, laptop-friendly); documents
score as their best chunk (MaxP) so chunk sizes stay comparable; exact inner-product
search over every chunk (the arithmetic of FAISS `IndexFlatIP`, in NumPy) with ties broken
by document id, so results never depend on corpus order; exact Shapley up to 5 components.

## MigrationBench

```bash
ragshift bench --dataset scifact
```

Plants faults with a known cause (query prefix removed, 64-token chunks, top_k 10 → 3,
a much weaker embedder), each next to a harmless decoy change, plus a no-op control
(shuffled document order).

First measured run, BEIR SciFact (5,183 abstracts, 300 test questions), baseline
`BAAI/bge-small-en-v1.5`, sentence chunks 256/32, top_k 10, margin 0.02, laptop CPU:

| scenario | planted in | metric | change | 95% CI | verdict | blamed |
|---|---|---|---|---|---|---|
| query prefix removed | embedder | ndcg@10 | +0.005 | [-0.009, +0.018] | PASS | embedder |
| 64-token chunks, no overlap | chunker | ndcg@10 | -0.003 | [-0.024, +0.018] | INCONCLUSIVE | chunker |
| top_k 10 → 3 | top_k | recall@10 | -0.124 | [-0.161, -0.089] | BLOCK | top_k |
| much weaker embedder | embedder | ndcg@10 | -0.198 | [-0.240, -0.157] | BLOCK | embedder |
| no-op (shuffled order) | none | ndcg@10 | +0.000 | [+0.000, +0.000] | PASS | - |

Flagged 2 of 4 planted faults, blamed the right component 4 of 4, no false alarm on the
no-op. The two unflagged faults did no measurable damage on SciFact: bge-small v1.5 works
almost as well without its query instruction, and small chunks barely matter for
claim-style questions. These two scenarios need faults that actually hurt (work in
progress); the numbers above are reported as measured.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Roadmap (v2)

Real-Traffic Check (test a migration on logged queries without labels, LLM judge only on
changed results, prediction-powered inference), Optuna search for the recommender, an
answer layer, question slices, GitHub Action, pytest plugin and MCP server.
