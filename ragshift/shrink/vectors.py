"""Shrink check on vectors you already have: any model, any vector database.

Export the document vectors (and, ideally, the vectors of real logged queries) from
wherever they live, as a 2-D NumPy array, and this compares the float32 top-k with the
top-k of each compressed index. No model download, no dataset, no labels.

    import numpy as np
    from ragshift import shrink_vectors
    r = shrink_vectors(np.load("docs.npy"), np.load("queries.npy"))
    print(r.chosen.spec if r.chosen else "keep float32")

Vectors are L2-normalised and compared by inner product, i.e. cosine similarity, which is
what most embedding models and vector databases use. Without query vectors, a sample of
the documents stands in for questions (each one's own vector is excluded from its
results). That checks the index geometry but is not the same as your traffic, and the
report says so.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ragshift.config import ConfigError, RagShiftConfig, parse_config
from ragshift.progress import SILENT, Reporter
from ragshift.shrink.analysis import (
    ShrinkResult,
    evaluate_method,
    fit_to_dim,
    parse_methods,
    pick,
    sort_methods,
    time_methods,
)
from ragshift.shrink.methods import CompressedIndex, Method
from ragshift.stats import bootstrap_indices

MAX_PSEUDO_QUERIES = 500
_QUERY_BATCH = 64  # bounds the (queries x documents) score matrix held at once
SUFFIXES = (".npy", ".npz")


def default_config() -> RagShiftConfig:
    """Default gate and shrink settings. The pipeline is a placeholder: arrays are given."""
    return parse_config({"baseline": {"retriever": {"kind": "bm25"}}})


def load_vectors(path: str | Path) -> np.ndarray:
    """Read a 2-D float array from .npy, or the only (or first) array in a .npz.

    Pickled object arrays are refused (``allow_pickle=False``): a vector file never needs
    them, and loading them can run code.
    """
    p = Path(path)
    if p.suffix.lower() not in SUFFIXES:
        raise ConfigError(f"{p}: expected a .npy or .npz file of vectors")
    if not p.is_file():
        raise ConfigError(f"{p}: file not found")
    try:
        data = np.load(p, allow_pickle=False)
    except ValueError as e:
        raise ConfigError(f"{p}: not a plain numeric array ({e})") from None
    if isinstance(data, np.lib.npyio.NpzFile):
        with data:
            if not data.files:
                raise ConfigError(f"{p}: the .npz holds no arrays")
            data = data[data.files[0]]
    return data


def _check(name: str, v: np.ndarray) -> np.ndarray:
    v = np.asarray(v)
    if v.ndim != 2 or v.shape[0] == 0 or v.shape[1] < 8:
        raise ConfigError(f"{name}: expected a 2-D array (n, dims) with dims >= 8, got {v.shape}")
    if not np.issubdtype(v.dtype, np.floating) and not np.issubdtype(v.dtype, np.integer):
        raise ConfigError(f"{name}: expected numbers, got dtype {v.dtype}")
    v = v.astype(np.float32, copy=False)
    if not np.isfinite(v).all():
        raise ConfigError(f"{name}: contains NaN or infinite values")
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms > 0, norms, 1.0)


def _fingerprint(*arrays: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=8)
    for a in arrays:
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _top_k(
    scores_fn: Callable[[np.ndarray], np.ndarray],
    queries: np.ndarray,
    k: int,
    exclude: np.ndarray | None,
) -> np.ndarray:
    """Top-k document indices per query, best first; ties broken by lower index."""
    out = np.empty((queries.shape[0], k), dtype=np.int64)
    for s in range(0, queries.shape[0], _QUERY_BATCH):
        sc = scores_fn(queries[s : s + _QUERY_BATCH])
        if exclude is not None:
            rows = np.arange(sc.shape[0])
            sc[rows, exclude[s : s + _QUERY_BATCH]] = -np.inf
        part = np.argpartition(-sc, k - 1, axis=1)[:, :k]
        for r in range(sc.shape[0]):
            ids = part[r]
            order = np.lexsort((ids, -sc[r, ids]))
            out[s + r] = ids[order]
    return out


def _as_rankings(top: np.ndarray, qids: list[str]) -> dict[str, list[str]]:
    return {q: [str(i) for i in row] for q, row in zip(qids, top, strict=True)}


def shrink_vectors(
    doc_vectors: np.ndarray,
    query_vectors: np.ndarray | None = None,
    *,
    config: RagShiftConfig | None = None,
    methods: list[str] | None = None,
    top_k: int = 10,
    name: str = "vectors",
    reporter: Reporter | None = None,
) -> ShrinkResult:
    """Label-free shrink check on arrays: which compression keeps the float32 top-k?

    `config` supplies the gate and shrink settings (confidence, min_agreement, price,
    projection); its dataset and pipeline sections are not used. Returns a
    `ShrinkResult` like `ragshift.shrink`, with `.chosen` the smallest safe method.
    """
    cfg = config or default_config()
    rep = reporter or SILENT
    docs = _check("document vectors", doc_vectors)
    n, dim = docs.shape
    if top_k < 1 or top_k >= n:
        raise ConfigError(f"top_k must be between 1 and {n - 1} for {n} documents")

    note: str | None = None
    exclude: np.ndarray | None = None
    if query_vectors is None:
        count = min(MAX_PSEUDO_QUERIES, n)
        exclude = np.sort(np.random.default_rng(cfg.gate.seed).choice(n, count, replace=False))
        queries = docs[exclude]
        note = (
            f"No query vectors were given, so {count} documents stood in as questions. "
            "Re-run with vectors of real logged queries for a verdict on your traffic."
        )
    else:
        queries = _check("query vectors", query_vectors)
        if queries.shape[1] != dim:
            raise ConfigError(
                f"query vectors have {queries.shape[1]} dims but document vectors have {dim}"
            )

    qids = [f"q{i}" for i in range(queries.shape[0])]
    idx = bootstrap_indices(len(qids), cfg.gate.n_boot, cfg.gate.seed)
    parsed, methods_note = fit_to_dim(parse_methods(methods or cfg.shrink.methods), dim)
    candidates = cfg.shrink.rescore_multiplier * top_k

    rep.step(f"Reference search (float32): {len(qids):,} questions over {n:,} vectors")
    ref = _as_rankings(_top_k(lambda q: q @ docs.T, queries, top_k, exclude), qids)

    results = []
    for i, m in enumerate(parsed, start=1):
        rep.step(f"Method {i}/{len(parsed)}: {m.spec}")
        index = CompressedIndex(m, docs, candidates)
        new = _as_rankings(_top_k(index.chunk_scores, queries, top_k, exclude), qids)
        results.append(evaluate_method(m, ref, new, qids, top_k, n, dim, cfg, idx))

    result = ShrinkResult(
        config=cfg,
        pipeline=None,
        qids=qids,
        n_vectors=n,
        dim=dim,
        top_k=top_k,
        metric=None,
        reference_scores=None,
        reference_bytes=round(n * Method().bytes_per_vector(dim)),
        methods=sort_methods(results),
        chosen=pick(results),
        data_fingerprint=_fingerprint(docs, queries),
        dataset_name=name,
        n_documents=n,
        source="vectors",
        queries_note=note,
        methods_note=methods_note,
    )
    time_methods(result, docs, queries, rep.step)
    return result
