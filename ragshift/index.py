"""`ragshift build` and `Index`: write a tested pipeline as a folder you can search.

    ragshift build tuned.yaml --out my-index
    ragshift search my-index "how does caffeine work?"

    from ragshift import Index
    hits = Index.load("my-index").search("how does caffeine work?", k=5)

The folder holds plain files, no pickles:

- ``manifest.json``: the pipeline, compression, sizes, model commit and a SHA-256 of
  every other file. Loading checks those hashes, so a corrupted or swapped file is caught.
- ``chunks.jsonl``: one line per chunk, ``{"doc": id, "text": ...}``, documents contiguous.
- ``vectors.npz``: the compressed vectors (float16, int8 codes, sign bits, ...).

Search runs the same code that `tune`, `shrink` and `run` measured (same chunking, same
compression, same MaxP document scoring and tie-breaks), so the index returns exactly
the rankings those numbers came from. The BM25 part of a hybrid index is rebuilt from
the chunks on load (a second or two per 100k chunks).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ragshift import __version__
from ragshift.config import ConfigError, PipelineConfig, RagShiftConfig
from ragshift.pipeline.chunkers import ChunkSet
from ragshift.pipeline.retrievers import (
    BM25Retriever,
    HybridRetriever,
    Retriever,
    doc_id_order,
    top_docs,
)
from ragshift.progress import SILENT, Reporter
from ragshift.shrink.methods import CompressedIndex, Method, parse_method

FORMAT = "ragshift-index"
FORMAT_VERSION = 1


class IndexLoadError(ValueError):
    """An index folder that cannot be loaded, with a readable message."""


@dataclass
class Hit:
    doc_id: str
    score: float
    text: str  # the best-matching chunk of the document

    def as_dict(self) -> dict:
        return {"doc_id": self.doc_id, "score": round(self.score, 6), "text": self.text}


@dataclass
class BuildResult:
    out_dir: Path
    pipeline: PipelineConfig
    compression: str
    n_docs: int
    n_chunks: int
    dim: int | None
    memory_bytes: int
    float32_bytes: int


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _chunkset(doc_of_chunk: list[str], texts: list[str]) -> ChunkSet:
    doc_ids: list[str] = []
    owner: list[int] = []
    starts: list[int] = []
    for i, d in enumerate(doc_of_chunk):
        if not doc_ids or doc_ids[-1] != d:
            doc_ids.append(d)
            starts.append(i)
        owner.append(len(doc_ids) - 1)
    if len(set(doc_ids)) != len(doc_ids):
        raise IndexLoadError("chunks.jsonl: the chunks of one document must be contiguous")
    return ChunkSet(
        doc_ids=doc_ids,
        texts=texts,
        owner=np.asarray(owner, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        n_tokens=np.asarray([len(t.split()) for t in texts], dtype=np.int64),
    )


def build_index(
    config: RagShiftConfig,
    out_dir: str | Path | None = None,
    *,
    compression: str | None = None,
    reporter: Reporter | None = None,
) -> BuildResult:
    """Chunk, embed and compress the baseline pipeline over the whole corpus, and write
    it to `out_dir` (default: build.out). Embeddings come from the cache when present."""
    from ragshift.engine import Engine
    from ragshift.env import model_commit

    rep = reporter or SILENT
    p = config.baseline
    spec = compression or config.build.compression
    method = parse_method(spec)
    out = Path(out_dir or config.build.out)
    rep.step(f"Loading dataset ({config.dataset.name or config.dataset.kind})")
    eng = Engine(config, reporter=rep)
    rep.step("Chunking")
    cs = eng.chunks(p.chunker)
    kind = p.retriever.kind
    dim = None
    memory = 0
    float32 = 0
    arrays: dict[str, np.ndarray] = {}
    if kind != "bm25":
        if p.embedder is None:
            raise ConfigError("a faiss or hybrid index needs baseline.embedder")
        rep.step("Embedding chunks")
        vectors = eng.passage_vectors(p.chunker, p.embedder)["vectors"]
        dim = int(vectors.shape[1])
        if method.dims and method.dims >= dim:
            raise ConfigError(f"compression {spec}: the model has only {dim} dimensions")
        rep.step(f"Compressing ({method.spec})")
        idx = CompressedIndex(method, vectors)
        arrays = idx.to_arrays()
        memory += idx.memory_bytes
        float32 += len(cs) * dim * 4
    elif not method.is_reference:
        method = Method()  # BM25 has no vectors to compress
    if kind != "faiss":
        bm25 = BM25Retriever(cs, p.retriever.bm25_k1, p.retriever.bm25_b)
        memory += bm25.memory_bytes()
        float32 += bm25.memory_bytes()

    rep.step(f"Writing {out}")
    out.mkdir(parents=True, exist_ok=True)
    chunks_path = out / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8", newline="\n") as f:
        for owner, text in zip(cs.owner, cs.texts, strict=True):
            f.write(json.dumps({"doc": cs.doc_ids[owner], "text": text}, ensure_ascii=False))
            f.write("\n")
    files = {"chunks.jsonl": chunks_path}
    if arrays:
        vec_path = out / "vectors.npz"
        np.savez(vec_path, **arrays)
        files["vectors.npz"] = vec_path
    elif (out / "vectors.npz").exists():
        (out / "vectors.npz").unlink()  # left over from an earlier dense build

    pipeline = p.model_dump(mode="json")
    pipeline.pop("name", None)
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "ragshift_version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": {"name": eng.dataset.name, "fingerprint": eng.data_fp},
        "pipeline": pipeline,
        "compression": method.spec,
        "rescore_candidates": config.shrink.rescore_multiplier * p.retriever.top_k,
        "n_docs": len(cs.doc_ids),
        "n_chunks": len(cs),
        "dim": dim,
        "memory_bytes": int(memory),
        "float32_bytes": int(float32),
        "model_commit": model_commit(p.embedder) if (p.embedder and kind != "bm25") else None,
        "files": {name: _sha256(path) for name, path in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return BuildResult(
        out_dir=out,
        pipeline=p,
        compression=method.spec,
        n_docs=len(cs.doc_ids),
        n_chunks=len(cs),
        dim=dim,
        memory_bytes=int(memory),
        float32_bytes=int(float32),
    )


class Index:
    """A built index: `Index.load(folder).search("question", k=5)`."""

    def __init__(self, folder: Path, manifest: dict, chunks: ChunkSet, retriever: Retriever):
        self.folder = folder
        self.manifest = manifest
        self.chunks = chunks
        self.retriever = retriever
        self.pipeline = PipelineConfig.model_validate(manifest["pipeline"])
        self.compression = str(manifest["compression"])
        self._tiebreak = doc_id_order(chunks.doc_ids)

    @property
    def top_k(self) -> int:
        return self.pipeline.retriever.top_k

    @property
    def memory_bytes(self) -> int:
        return int(self.manifest["memory_bytes"])

    @classmethod
    def load(cls, folder: str | Path, *, check: bool = True) -> Index:
        from ragshift.pipeline.embedders import load_embedder
        from ragshift.shrink.retriever import CompressedDenseRetriever

        folder = Path(folder)
        mpath = folder / "manifest.json"
        if not mpath.exists():
            raise IndexLoadError(f"{folder} is not a RAGShift index (no manifest.json)")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if manifest.get("format") != FORMAT:
            raise IndexLoadError(f"{mpath} is not a RAGShift index manifest")
        if int(manifest.get("format_version", 0)) > FORMAT_VERSION:
            raise IndexLoadError(
                f"{folder} was written by a newer RAGShift ({manifest.get('ragshift_version')}); "
                "upgrade ragshift to load it"
            )
        for name, digest in manifest.get("files", {}).items():
            path = folder / name
            if not path.exists():
                raise IndexLoadError(f"{folder}: {name} is missing")
            if check and _sha256(path) != digest:
                raise IndexLoadError(f"{folder}: {name} changed since the index was built")

        docs: list[str] = []
        texts: list[str] = []
        with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                docs.append(str(row["doc"]))
                texts.append(str(row["text"]))
        cs = _chunkset(docs, texts)
        p = PipelineConfig.model_validate(manifest["pipeline"])
        kind = p.retriever.kind
        dense = None
        if kind != "bm25":
            em = p.embedder
            assert em is not None
            with np.load(folder / "vectors.npz", allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            method = parse_method(manifest["compression"])
            dense = CompressedDenseRetriever.__new__(CompressedDenseRetriever)
            dense.chunks = cs
            dense.method = method
            dense.index = CompressedIndex.from_arrays(
                method, arrays, int(manifest["dim"]), int(manifest["rescore_candidates"])
            )
            if dense.index.n != len(cs):
                raise IndexLoadError(f"{folder}: vectors.npz and chunks.jsonl have different sizes")
            dense.dim = dense.index.dim
            dense._embedder_factory = lambda: load_embedder(em)
            dense.batch_size = em.batch_size
        retriever: Retriever
        if kind == "faiss":
            assert dense is not None
            retriever = dense
        else:
            bm25 = BM25Retriever(cs, p.retriever.bm25_k1, p.retriever.bm25_b)
            retriever = bm25 if dense is None else HybridRetriever(dense, bm25, p.retriever.alpha)  # type: ignore[arg-type]
        return cls(folder, manifest, cs, retriever)

    def _query_prefix(self) -> str:
        from ragshift.pipeline.embedders import resolve_prefixes

        em = self.pipeline.embedder
        if self.pipeline.retriever.kind == "bm25" or em is None:
            return ""
        return resolve_prefixes(em)[0]

    def _query_vectors(self, texts: list[str]) -> np.ndarray | None:
        from ragshift.pipeline.embedders import load_embedder

        em = self.pipeline.embedder
        if self.pipeline.retriever.kind == "bm25" or em is None:
            return None
        prefix = self._query_prefix()
        return load_embedder(em).encode([prefix + t for t in texts], em.batch_size)

    def _best_chunk(self, row: int, doc: int, qv: np.ndarray | None, texts: list[str]) -> str:
        lo = int(self.chunks.starts[doc])
        hi = (
            int(self.chunks.starts[doc + 1])
            if doc + 1 < len(self.chunks.starts)
            else len(self.chunks)
        )
        if hi - lo == 1:
            return self.chunks.texts[lo]
        r = self.retriever
        dense = getattr(r, "dense", r if hasattr(r, "index") else None)
        if dense is not None and qv is not None:
            from ragshift.shrink.methods import truncate

            q = truncate(qv[row : row + 1], dense.index.method.dims)
            codes = dense.index
            # score only this document's chunks, exactly (float decode of the stored codes)
            if codes._float is not None:
                cand = codes._float[lo:hi].astype(np.float32) @ q[0]
            elif codes._int8 is not None:
                cand = codes._int8.decode(slice(lo, hi)) @ q[0]
            else:
                bits = np.unpackbits(codes._bits[lo:hi], axis=1, count=codes.stored_dim)
                cand = (2.0 * bits - 1.0) @ np.where(q[0] > 0, 1.0, -1.0)
        else:
            bm25 = r if isinstance(r, BM25Retriever) else r.sparse  # type: ignore[attr-defined]
            cand = bm25.chunk_scores([texts[row]])[0, lo:hi]
        return self.chunks.texts[lo + int(np.argmax(cand))]

    def search(self, query: str | list[str], k: int | None = None) -> list[Hit] | list[list[Hit]]:
        """Top-k documents for one question (a list of Hits) or for several (a list of
        lists). k defaults to the top_k the pipeline was tested with."""
        single = isinstance(query, str)
        texts = [query] if single else list(query)
        k = k or self.top_k
        qv = self._query_vectors(texts)
        scores = self.retriever.doc_scores(texts, self._query_prefix(), qv)
        order = top_docs(scores, k, self._tiebreak)
        out: list[list[Hit]] = []
        for row, docs in enumerate(order):
            out.append(
                [
                    Hit(
                        self.chunks.doc_ids[d],
                        float(scores[row, d]),
                        self._best_chunk(row, int(d), qv, texts),
                    )
                    for d in docs
                ]
            )
        return out[0] if single else out


__all__ = ["BuildResult", "Hit", "Index", "build_index"]
