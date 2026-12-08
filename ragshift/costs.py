"""Cost and latency, measured rather than guessed.

index memory = chunks x dimensions x 4 bytes (dense) + postings x 8 bytes (BM25)
embedding cost = tokens x price per million tokens / 1e6 (0 for local models)
latency = per-query wall time (embed the query + search), p50 and p95 after a warm-up
"""

from __future__ import annotations

import time

import numpy as np

from ragshift.config import CostsConfig
from ragshift.pipeline.retrievers import Retriever


def price_per_million(model: str | None, cfg: CostsConfig) -> float:
    if not model:
        return 0.0
    return float(cfg.prices_per_million_tokens.get(model, 0.0))


def measure_latency(
    retriever: Retriever,
    queries: list[str],
    query_prefix: str,
    top_k: int,
    warmup: int = 5,
) -> tuple[float, float]:
    """Return (p50, p95) in milliseconds over single-query searches."""
    if not queries:
        return 0.0, 0.0
    for q in queries[:warmup]:
        retriever.rank([q], top_k, query_prefix)
    times = []
    for q in queries:
        start = time.perf_counter()
        retriever.rank([q], top_k, query_prefix)
        times.append((time.perf_counter() - start) * 1000.0)
    arr = np.asarray(times)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def ratio(ref: float, new: float) -> str:
    """'1.5x', '4x', '32x': one decimal below 10 so 1.5x is never shown as 2x."""
    if not new:
        return "-"
    x = ref / new
    return f"{x:.1f}x".replace(".0x", "x") if x < 10 else f"{x:.0f}x"


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"
