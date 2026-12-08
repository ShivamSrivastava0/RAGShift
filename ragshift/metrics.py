"""Retrieval metrics per question: hit@k, recall@k, MRR@k, nDCG@k (linear gain, like trec_eval)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ragshift.config import METRIC_RE


def hit_at_k(ranked: Sequence[str], rels: dict[str, int], k: int) -> float:
    return 1.0 if any(rels.get(d, 0) > 0 for d in ranked[:k]) else 0.0


def recall_at_k(ranked: Sequence[str], rels: dict[str, int], k: int) -> float:
    relevant = {d for d, g in rels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], rels: dict[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], rels: dict[str, int], k: int) -> float:
    ideal = dcg(sorted((g for g in rels.values() if g > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([max(rels.get(d, 0), 0) for d in ranked[:k]]) / ideal


_FUNCS = {"hit": hit_at_k, "recall": recall_at_k, "mrr": mrr_at_k, "ndcg": ndcg_at_k}


def parse_metric(spec: str) -> tuple[str, int]:
    m = METRIC_RE.match(spec.strip().lower())
    if not m:
        raise ValueError(f"unknown metric {spec!r}")
    return m.group(1), int(m.group(2))


def score(spec: str, ranked: Sequence[str], rels: dict[str, int]) -> float:
    name, k = parse_metric(spec)
    return _FUNCS[name](ranked, rels, k)


def score_queries(
    spec: str,
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    qids: Sequence[str],
) -> np.ndarray:
    """Per-question scores in the order of `qids`."""
    name, k = parse_metric(spec)
    fn = _FUNCS[name]
    return np.asarray(
        [fn(rankings.get(q, []), qrels.get(q, {}), k) for q in qids], dtype=np.float64
    )
