# Benchmarks

Every table here is the unedited output of the command above it, run on one laptop
(Intel i7-13650HX, RTX 4050 for embedding, Windows 11, Python 3.14; RAGShift 0.4.0, and 0.5.0 for TuneBench).
Search timings use the CPU only. Rows marked **no** are misses and stay in.

To reproduce, install `ragshift[models,speed]` and run the commands. Datasets and models
download on first use; the five BEIR datasets take about 330 MB unpacked (SCIDOCS is most of it).

## ShrinkBench: does the label-free verdict make the right call?

For each model, dataset and compression method, RAGShift runs the label-free check
(agreement with the float32 top 10) and the labelled check (nDCG@10 against BEIR's
relevance judgements) on the same questions, and counts how often they agree on ship
(PASS) versus don't ship (WARN, BLOCK or INCONCLUSIVE).

SciFact and NFCorpus were used to choose the defaults (the re-scoring shortlist depth
and the 0.90 agreement threshold), so they are marked "tuning". ArguAna, SCIDOCS and
FiQA were not looked at before these runs.

`dims:N` truncates models that were not trained for Matryoshka truncation, a compression
that should fail; it is there to check that failures are caught.

Speed is only measured on indexes of 20,000 vectors or more; below that, fixed
per-query overhead dominates and the ratio means little.

### bge-small-en-v1.5

```bash
ragshift bench --suite shrink --embedder BAAI/bge-small-en-v1.5 --dataset scifact,nfcorpus,arguana,scidocs,fiqa
```

| model | dataset | vectors | method | index vs float32 | speed vs float32 | kept top-10 | label-free verdict | ndcg@10 change | CI | labelled verdict | same call |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bge-small-en-v1.5 | scifact (tuning) | 6,642 | binary+rescore | 3.1% | - | 0.957 | PASS | -0.006 | [-0.013, -0.000] | PASS | yes |
| bge-small-en-v1.5 | scifact (tuning) | 6,642 | binary | 3.1% | - | 0.463 | BLOCK | -0.083 | [-0.111, -0.055] | BLOCK | yes |
| bge-small-en-v1.5 | scifact (tuning) | 6,642 | int8 | 25.0% | - | 0.995 | PASS | -0.000 | [-0.004, +0.003] | PASS | yes |
| bge-small-en-v1.5 | scifact (tuning) | 6,642 | dims:128 | 33.3% | - | 0.521 | BLOCK | -0.080 | [-0.106, -0.056] | BLOCK | yes |
| bge-small-en-v1.5 | scifact (tuning) | 6,642 | float16 | 50.0% | - | 0.998 | PASS | +0.001 | [+0.000, +0.003] | PASS | yes |
| bge-small-en-v1.5 | scifact (tuning) | 6,642 | dims:256 | 66.7% | - | 0.742 | BLOCK | -0.022 | [-0.036, -0.008] | WARN | yes |
| bge-small-en-v1.5 | nfcorpus (tuning) | 5,083 | binary+rescore | 3.1% | - | 0.923 | PASS | +0.001 | [-0.002, +0.004] | PASS | yes |
| bge-small-en-v1.5 | nfcorpus (tuning) | 5,083 | binary | 3.1% | - | 0.428 | BLOCK | -0.070 | [-0.087, -0.054] | BLOCK | yes |
| bge-small-en-v1.5 | nfcorpus (tuning) | 5,083 | int8 | 25.0% | - | 0.993 | PASS | +0.001 | [-0.000, +0.002] | PASS | yes |
| bge-small-en-v1.5 | nfcorpus (tuning) | 5,083 | dims:128 | 33.3% | - | 0.473 | BLOCK | -0.054 | [-0.068, -0.041] | BLOCK | yes |
| bge-small-en-v1.5 | nfcorpus (tuning) | 5,083 | float16 | 50.0% | - | 0.999 | PASS | -0.000 | [-0.000, +0.000] | PASS | yes |
| bge-small-en-v1.5 | nfcorpus (tuning) | 5,083 | dims:256 | 66.7% | - | 0.700 | BLOCK | -0.018 | [-0.025, -0.011] | WARN | yes |
| bge-small-en-v1.5 | arguana | 9,877 | binary+rescore | 3.1% | - | 0.991 | PASS | -0.001 | [-0.002, +0.000] | PASS | yes |
| bge-small-en-v1.5 | arguana | 9,877 | binary | 3.1% | - | 0.678 | BLOCK | -0.071 | [-0.080, -0.062] | BLOCK | yes |
| bge-small-en-v1.5 | arguana | 9,877 | int8 | 25.0% | - | 0.994 | PASS | -0.000 | [-0.001, +0.000] | PASS | yes |
| bge-small-en-v1.5 | arguana | 9,877 | dims:128 | 33.3% | - | 0.709 | BLOCK | -0.045 | [-0.053, -0.037] | BLOCK | yes |
| bge-small-en-v1.5 | arguana | 9,877 | float16 | 50.0% | - | 0.999 | PASS | +0.000 | [-0.000, +0.000] | PASS | yes |
| bge-small-en-v1.5 | arguana | 9,877 | dims:256 | 66.7% | - | 0.853 | BLOCK | -0.010 | [-0.014, -0.005] | PASS | **no** |
| bge-small-en-v1.5 | scidocs | 29,172 | binary+rescore | 3.1% | 9.07x | 0.974 | PASS | -0.000 | [-0.001, +0.001] | PASS | yes |
| bge-small-en-v1.5 | scidocs | 29,172 | binary | 3.1% | 30.64x | 0.499 | BLOCK | -0.044 | [-0.052, -0.037] | BLOCK | yes |
| bge-small-en-v1.5 | scidocs | 29,172 | int8 | 25.0% | 0.28x | 0.992 | PASS | +0.000 | [-0.001, +0.001] | PASS | yes |
| bge-small-en-v1.5 | scidocs | 29,172 | dims:128 | 33.3% | 6.48x | 0.573 | BLOCK | -0.036 | [-0.043, -0.030] | BLOCK | yes |
| bge-small-en-v1.5 | scidocs | 29,172 | float16 | 50.0% | 0.19x | 0.999 | PASS | -0.000 | [-0.000, +0.000] | PASS | yes |
| bge-small-en-v1.5 | scidocs | 29,172 | dims:256 | 66.7% | 1.52x | 0.767 | BLOCK | -0.013 | [-0.016, -0.009] | PASS | **no** |
| bge-small-en-v1.5 | fiqa | 66,174 | binary+rescore | 3.1% | 13.11x | 0.925 | PASS | -0.004 | [-0.009, -0.001] | PASS | yes |
| bge-small-en-v1.5 | fiqa | 66,174 | binary | 3.1% | 24.70x | 0.413 | BLOCK | -0.104 | [-0.123, -0.087] | BLOCK | yes |
| bge-small-en-v1.5 | fiqa | 66,174 | int8 | 25.0% | 0.30x | 0.987 | PASS | -0.001 | [-0.002, +0.001] | PASS | yes |
| bge-small-en-v1.5 | fiqa | 66,174 | dims:128 | 33.3% | 3.53x | 0.470 | BLOCK | -0.073 | [-0.088, -0.059] | BLOCK | yes |
| bge-small-en-v1.5 | fiqa | 66,174 | float16 | 50.0% | 0.22x | 0.999 | PASS | -0.000 | [-0.000, +0.000] | PASS | yes |
| bge-small-en-v1.5 | fiqa | 66,174 | dims:256 | 66.7% | 1.76x | 0.716 | BLOCK | -0.027 | [-0.036, -0.017] | WARN | yes |

All cases: same ship / don't-ship call in 28/30 cases; label-free said ship where labels said don't in 0.

Held-out datasets only: same ship / don't-ship call in 16/18 cases; label-free said ship where labels said don't in 0.

Speed: float32 search time / method search time, FAISS exact search, one thread, median of single queries; '-' = not measured (index under 20,000 vectors or FAISS not installed).

### e5-small-v2

```bash
ragshift bench --suite shrink --embedder intfloat/e5-small-v2 --dataset scifact,nfcorpus,arguana,scidocs,fiqa
```

| model | dataset | vectors | method | index vs float32 | speed vs float32 | kept top-10 | label-free verdict | ndcg@10 change | CI | labelled verdict | same call |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5-small-v2 | scifact (tuning) | 6,642 | binary+rescore | 3.1% | - | 0.658 | BLOCK | -0.050 | [-0.076, -0.026] | BLOCK | yes |
| e5-small-v2 | scifact (tuning) | 6,642 | binary | 3.1% | - | 0.177 | BLOCK | -0.363 | [-0.407, -0.318] | BLOCK | yes |
| e5-small-v2 | scifact (tuning) | 6,642 | int8 | 25.0% | - | 0.989 | PASS | -0.000 | [-0.004, +0.003] | PASS | yes |
| e5-small-v2 | scifact (tuning) | 6,642 | dims:128 | 33.3% | - | 0.382 | BLOCK | -0.141 | [-0.174, -0.108] | BLOCK | yes |
| e5-small-v2 | scifact (tuning) | 6,642 | float16 | 50.0% | - | 0.999 | PASS | +0.000 | [+0.000, +0.000] | PASS | yes |
| e5-small-v2 | scifact (tuning) | 6,642 | dims:256 | 66.7% | - | 0.642 | BLOCK | -0.034 | [-0.051, -0.017] | INCONCLUSIVE | yes |
| e5-small-v2 | nfcorpus (tuning) | 5,083 | binary+rescore | 3.1% | - | 0.672 | BLOCK | -0.018 | [-0.031, -0.007] | WARN | yes |
| e5-small-v2 | nfcorpus (tuning) | 5,083 | binary | 3.1% | - | 0.188 | BLOCK | -0.175 | [-0.199, -0.152] | BLOCK | yes |
| e5-small-v2 | nfcorpus (tuning) | 5,083 | int8 | 25.0% | - | 0.989 | PASS | -0.001 | [-0.003, -0.000] | PASS | yes |
| e5-small-v2 | nfcorpus (tuning) | 5,083 | dims:128 | 33.3% | - | 0.398 | BLOCK | -0.074 | [-0.091, -0.058] | BLOCK | yes |
| e5-small-v2 | nfcorpus (tuning) | 5,083 | float16 | 50.0% | - | 1.000 | PASS | +0.000 | [+0.000, +0.000] | PASS | yes |
| e5-small-v2 | nfcorpus (tuning) | 5,083 | dims:256 | 66.7% | - | 0.646 | BLOCK | -0.023 | [-0.033, -0.014] | WARN | yes |
| e5-small-v2 | arguana | 9,877 | binary+rescore | 3.1% | - | 0.763 | BLOCK | -0.030 | [-0.038, -0.022] | BLOCK | yes |
| e5-small-v2 | arguana | 9,877 | binary | 3.1% | - | 0.294 | BLOCK | -0.204 | [-0.217, -0.191] | BLOCK | yes |
| e5-small-v2 | arguana | 9,877 | int8 | 25.0% | - | 0.991 | PASS | +0.001 | [-0.000, +0.002] | PASS | yes |
| e5-small-v2 | arguana | 9,877 | dims:128 | 33.3% | - | 0.470 | BLOCK | -0.155 | [-0.166, -0.144] | BLOCK | yes |
| e5-small-v2 | arguana | 9,877 | float16 | 50.0% | - | 0.999 | PASS | -0.000 | [-0.001, +0.000] | PASS | yes |
| e5-small-v2 | arguana | 9,877 | dims:256 | 66.7% | - | 0.728 | BLOCK | -0.054 | [-0.061, -0.047] | BLOCK | yes |
| e5-small-v2 | scidocs | 29,172 | binary+rescore | 3.1% | 5.82x | 0.619 | BLOCK | -0.024 | [-0.030, -0.018] | WARN | yes |
| e5-small-v2 | scidocs | 29,172 | binary | 3.1% | 21.14x | 0.170 | BLOCK | -0.113 | [-0.124, -0.102] | BLOCK | yes |
| e5-small-v2 | scidocs | 29,172 | int8 | 25.0% | 0.22x | 0.984 | PASS | -0.000 | [-0.001, +0.000] | PASS | yes |
| e5-small-v2 | scidocs | 29,172 | dims:128 | 33.3% | 5.05x | 0.370 | BLOCK | -0.056 | [-0.065, -0.048] | BLOCK | yes |
| e5-small-v2 | scidocs | 29,172 | float16 | 50.0% | 0.16x | 0.999 | PASS | -0.000 | [-0.000, +0.000] | PASS | yes |
| e5-small-v2 | scidocs | 29,172 | dims:256 | 66.7% | 1.51x | 0.650 | BLOCK | -0.016 | [-0.020, -0.011] | WARN | yes |
| e5-small-v2 | fiqa | 66,174 | binary+rescore | 3.1% | 8.74x | 0.478 | BLOCK | -0.089 | [-0.108, -0.071] | BLOCK | yes |
| e5-small-v2 | fiqa | 66,174 | binary | 3.1% | 19.09x | 0.110 | BLOCK | -0.283 | [-0.309, -0.258] | BLOCK | yes |
| e5-small-v2 | fiqa | 66,174 | int8 | 25.0% | 0.23x | 0.983 | PASS | +0.001 | [-0.001, +0.003] | PASS | yes |
| e5-small-v2 | fiqa | 66,174 | dims:128 | 33.3% | 2.95x | 0.344 | BLOCK | -0.123 | [-0.142, -0.106] | BLOCK | yes |
| e5-small-v2 | fiqa | 66,174 | float16 | 50.0% | 0.17x | 0.998 | PASS | -0.000 | [-0.000, +0.000] | PASS | yes |
| e5-small-v2 | fiqa | 66,174 | dims:256 | 66.7% | 1.52x | 0.631 | BLOCK | -0.037 | [-0.049, -0.026] | BLOCK | yes |

All cases: same ship / don't-ship call in 30/30 cases; label-free said ship where labels said don't in 0.

Held-out datasets only: same ship / don't-ship call in 18/18 cases; label-free said ship where labels said don't in 0.

Speed: float32 search time / method search time, FAISS exact search, one thread, median of single queries; '-' = not measured (index under 20,000 vectors or FAISS not installed).

### bge-base-en-v1.5 (768 dimensions)

```bash
ragshift bench --suite shrink --embedder BAAI/bge-base-en-v1.5 --dataset scifact,nfcorpus,arguana
```

| model | dataset | vectors | method | index vs float32 | speed vs float32 | kept top-10 | label-free verdict | ndcg@10 change | CI | labelled verdict | same call |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bge-base-en-v1.5 | scifact (tuning) | 6,642 | binary+rescore | 3.1% | - | 0.985 | PASS | +0.000 | [+0.000, +0.001] | PASS | yes |
| bge-base-en-v1.5 | scifact (tuning) | 6,642 | binary | 3.1% | - | 0.556 | BLOCK | -0.080 | [-0.106, -0.055] | BLOCK | yes |
| bge-base-en-v1.5 | scifact (tuning) | 6,642 | dims:128 | 16.7% | - | 0.479 | BLOCK | -0.084 | [-0.114, -0.056] | BLOCK | yes |
| bge-base-en-v1.5 | scifact (tuning) | 6,642 | int8 | 25.0% | - | 0.995 | PASS | +0.000 | [+0.000, +0.001] | PASS | yes |
| bge-base-en-v1.5 | scifact (tuning) | 6,642 | dims:256 | 33.3% | - | 0.641 | BLOCK | -0.034 | [-0.055, -0.014] | INCONCLUSIVE | yes |
| bge-base-en-v1.5 | scifact (tuning) | 6,642 | float16 | 50.0% | - | 1.000 | PASS | +0.000 | [+0.000, +0.000] | PASS | yes |
| bge-base-en-v1.5 | nfcorpus (tuning) | 5,083 | binary+rescore | 3.1% | - | 0.962 | PASS | +0.000 | [-0.001, +0.001] | PASS | yes |
| bge-base-en-v1.5 | nfcorpus (tuning) | 5,083 | binary | 3.1% | - | 0.506 | BLOCK | -0.041 | [-0.054, -0.029] | BLOCK | yes |
| bge-base-en-v1.5 | nfcorpus (tuning) | 5,083 | dims:128 | 16.7% | - | 0.430 | BLOCK | -0.074 | [-0.091, -0.058] | BLOCK | yes |
| bge-base-en-v1.5 | nfcorpus (tuning) | 5,083 | int8 | 25.0% | - | 0.996 | PASS | +0.001 | [-0.000, +0.002] | PASS | yes |
| bge-base-en-v1.5 | nfcorpus (tuning) | 5,083 | dims:256 | 33.3% | - | 0.602 | BLOCK | -0.024 | [-0.035, -0.014] | WARN | yes |
| bge-base-en-v1.5 | nfcorpus (tuning) | 5,083 | float16 | 50.0% | - | 0.999 | PASS | -0.000 | [-0.001, +0.000] | PASS | yes |
| bge-base-en-v1.5 | arguana | 9,877 | binary+rescore | 3.1% | - | 0.996 | PASS | +0.000 | [-0.000, +0.001] | PASS | yes |
| bge-base-en-v1.5 | arguana | 9,877 | binary | 3.1% | - | 0.721 | BLOCK | -0.048 | [-0.056, -0.040] | BLOCK | yes |
| bge-base-en-v1.5 | arguana | 9,877 | dims:128 | 16.7% | - | 0.667 | BLOCK | -0.062 | [-0.070, -0.053] | BLOCK | yes |
| bge-base-en-v1.5 | arguana | 9,877 | int8 | 25.0% | - | 0.996 | PASS | +0.000 | [-0.000, +0.001] | PASS | yes |
| bge-base-en-v1.5 | arguana | 9,877 | dims:256 | 33.3% | - | 0.781 | BLOCK | -0.019 | [-0.025, -0.014] | WARN | yes |
| bge-base-en-v1.5 | arguana | 9,877 | float16 | 50.0% | - | 1.000 | PASS | +0.000 | [+0.000, +0.000] | PASS | yes |

All cases: same ship / don't-ship call in 18/18 cases; label-free said ship where labels said don't in 0.

Held-out datasets only: same ship / don't-ship call in 6/6 cases; label-free said ship where labels said don't in 0.

Speed: float32 search time / method search time, FAISS exact search, one thread, median of single queries; '-' = not measured (index under 20,000 vectors or FAISS not installed).

### What the numbers say

- **78 cases, 76 same calls, 0 unsafe ones.** The two misses are both `dims:256` on
  bge-small (ArguAna, SCIDOCS): labels said the loss was within the margin, agreement said
  too much of the top 10 changed. The check erred on the side of not shipping.
- **The model matters more than the method.** binary+rescore is lossless on bge-small and
  bge-base and costs e5-small-v2 between 0.018 and 0.089 nDCG@10. A table of "safe
  compression settings" cannot tell you this; a run on your own model can.
- **float16 and int8 are not faster in FAISS exact search.** They save memory but search
  3-6x slower than float32 on this CPU, because FAISS converts each code back to float as it
  compares. Binary codes are both smaller and faster.

## TuneBench: does the tuned pick hold up on questions it never saw?

Each tune starts from a common default (bge-small-en-v1.5, 256-token sentence chunks with
32 overlap, dense search, top 10, float32) and tries 38 setups: bge-small-en-v1.5,
bge-base-en-v1.5 and e5-small-v2; 256/32 and 512/64 chunks; dense, hybrid and BM25
search; float32, int8 and binary+rescore. Each dataset is tuned with three different
question splits (seeds 7, 11, 13). Picks are made on half of the questions and checked
once against the default on the other half; "optimism" is the pick's tuning score minus
its held-out score, "regret" is how far the chosen setup's held-out score is from the
best of all 38 in hindsight.

```bash
ragshift bench --suite tune --dataset scifact,nfcorpus,arguana,scidocs,fiqa
```

| dataset | split | chosen | held-out change (CI) | verdict | size vs today | optimism | regret |
|---|---|---|---|---|---|---|---|
| scifact | 7 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.022 (-0.006, +0.050) | PASS | 20x smaller | +0.044 | 0.005 |
| scifact | 11 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.011 (-0.017, +0.038) | PASS | 20x smaller | -0.026 | 0.005 |
| scifact | 13 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.042 (+0.012, +0.072) | PASS | 20x smaller | -0.002 | 0.004 |
| nfcorpus | 7 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.027 (+0.009, +0.045) | PASS | 22x smaller | -0.007 | 0.002 |
| nfcorpus | 11 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.031 (+0.012, +0.051) | PASS | 22x smaller | +0.050 | 0.002 |
| nfcorpus | 13 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.016 (-0.003, +0.037) | PASS | 22x smaller | +0.000 | 0.004 |
| arguana | 7 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.021 (+0.010, +0.032) | PASS | 18x smaller | +0.015 | 0.000 |
| arguana | 11 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.020 (+0.008, +0.032) | PASS | 18x smaller | +0.001 | 0.000 |
| arguana | 13 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.019 (+0.008, +0.030) | PASS | 18x smaller | -0.008 | 0.000 |
| scidocs | 7 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.011 (+0.001, +0.022) | PASS | 18x smaller | +0.017 | 0.000 |
| scidocs | 11 | bge-small-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.002 (-0.000, +0.004) | PASS | 36x smaller | -0.008 | 0.014 |
| scidocs | 13 | bge-base-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.005 (-0.005, +0.016) | PASS | 18x smaller | +0.019 | 0.000 |
| fiqa | 7 | bge-small-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | +0.007 (-0.003, +0.017) | PASS | 36x smaller | -0.044 | 0.008 |
| fiqa | 11 | bge-small-en-v1.5, sentence 512/64, faiss, k10, binary+rescore | -0.001 (-0.011, +0.008) | PASS | 36x smaller | +0.057 | 0.011 |
| fiqa | 13 | keep baseline | -0.010 (-0.034, +0.012) | INCONCLUSIVE | same | +0.019 | 0.001 |

What the numbers say:

- **14 of 15 tunes switched, and every switch passed the held-out check** (non-inferior
  within 0.02 nDCG@10). In 7 of the 15 the held-out interval is entirely above zero: a
  measurable improvement, not only "no worse".
- **The chosen indexes are 18-36x smaller** than the default's float32 index: 512-token
  chunks mean fewer vectors, and binary+rescore stores 1 bit per dimension in memory.
- **Mean held-out gain +0.015 nDCG@10**, mean regret 0.004 (largest 0.014): the pick is
  close to the best setup hindsight would have chosen.
- **Optimism averages +0.008 but swings from -0.044 to +0.057 per split.** With about
  150-325 questions per half, a single tuning score is noisy, which is why the pick is
  made with intervals and confirmed on held-out questions instead of trusting the top
  score.
- **One pick failed its check** (FiQA, split 13: -0.010, interval -0.034 to +0.012,
  INCONCLUSIVE), so tune kept the default, as designed. One switch (FiQA, split 11)
  scored 0.001 below the default on held-out questions, well inside the margin.
- Across splits the pick is stable: bge-base with 512-token chunks and binary+rescore on
  four datasets; bge-small with the same settings on FiQA and one SCIDOCS split. Hybrid
  and BM25 search never won on these datasets with these models.

## Search speed

```bash
ragshift bench --suite speed
```

### Search speed (FAISS exact search, one thread, median of 100 single queries, top 10)

| vectors | dims | method | ms / query | vs float32 |
|---|---|---|---|---|
| 100,000 | 384 | float32 | 7.64 | 1.00x |
| 100,000 | 384 | float16 | 37.16 | 0.21x |
| 100,000 | 384 | int8 | 26.84 | 0.28x |
| 100,000 | 384 | binary+rescore | 0.52 | 14.75x |
| 100,000 | 384 | binary | 0.28 | 26.83x |
| 1,000,000 | 384 | float32 | 79.16 | 1.00x |
| 1,000,000 | 384 | float16 | 383.00 | 0.21x |
| 1,000,000 | 384 | int8 | 272.76 | 0.29x |
| 1,000,000 | 384 | binary+rescore | 4.44 | 17.85x |
| 1,000,000 | 384 | binary | 4.47 | 17.71x |

binary+rescore re-scores a Hamming shortlist of 300 with int8 codes. Random unit vectors: speed depends on size and dimension, not content.

Timings on a laptop move by roughly 10-30% between runs (FiQA's binary+rescore measured
13.1x in the ShrinkBench run, and 9.6x and 12x in two runs of the README screenshot). Compare methods
within one run, not across machines.

## MigrationBench: planted faults with known causes

```bash
ragshift bench --suite migration --dataset scifact
```

Each fault sits next to a harmless decoy change in another component, so blame has to
pick the right one. The no-op control changes nothing and must pass.

| scenario | planted in | metric | change | CI | verdict | expected | blamed | ok |
|---|---|---|---|---|---|---|---|---|
| query-prefix-removed | embedder | ndcg@10 | -0.016 | [-0.035, +0.003] | INCONCLUSIVE | BLOCK/WARN | - | **no** |
| chunk-size-unit | chunker | ndcg@10 | -0.051 | [-0.077, -0.026] | BLOCK | BLOCK/WARN | chunker | yes |
| top-k-cut | top_k | recall@10 | -0.124 | [-0.161, -0.089] | BLOCK | BLOCK/WARN | top_k | yes |
| weak-embedder | embedder | ndcg@10 | -0.198 | [-0.240, -0.157] | BLOCK | BLOCK | embedder | yes |
| no-op | none | ndcg@10 | +0.000 | [+0.000, +0.000] | PASS | PASS | - | yes |

Faults flagged: 3/4; right component blamed: 3/4; false alarms on no-op: 0/1

The `query: ` prefix fault on e5-small-v2 costs 0.016 nDCG@10, less than the 0.02
allowed drop, and its interval reaches past zero, so the verdict is INCONCLUSIVE. Since
0.4.0, blame names a main cause only when its interval excludes zero; this one does not,
so none is named (0.3.0 named the embedder and scored 4/4 on blame; the stricter rule
costs that point and stops RAGShift from naming a cause it cannot support).
INCONCLUSIVE still fails a CI gate by default.

## History

- 0.2.0 used a re-scoring shortlist of 4 x top-k; binary+rescore kept only 82-88% of the
  float32 top 10, and the label-free check disagreed with labels in 2 of 12 cases.
- 0.3.0 raised the shortlist to 10 x top-k with asymmetric binary scoring (float query
  against binary documents): 12 of 12 on SciFact and NFCorpus.
- 0.4.0 switched binary search to symmetric Hamming distance, which is what FAISS and
  vector databases actually run and what makes binary search fast. It is less precise,
  so the shortlist went to 30 x top-k to keep agreement above 0.92. The 0.3.0 numbers
  were more optimistic than what a real binary index returns; these replace them.
