"""Embedders: a sentence-transformers wrapper with correct query/passage prefixes, and a
dependency-free hashing embedder for tests and offline demos (model name "hash" or "hash:<dim>").
"""

from __future__ import annotations

import os
import re
import zlib
from typing import Protocol

import numpy as np

from ragshift.config import EmbedderConfig

BGE_QUERY = "Represent this sentence for searching relevant passages: "

_WORD = re.compile(r"\w+")


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray: ...

    def count_tokens(self, texts: list[str]) -> list[int]: ...


def auto_prefixes(model: str) -> tuple[str, str]:
    """Query and passage prefixes that a model was trained with (empty when none)."""
    name = model.lower()
    if "e5" in name.split("/")[-1].split("-"):
        return "query: ", "passage: "
    if "nomic-embed" in name:
        return "search_query: ", "search_document: "
    if "bge" in name and "-en" in name and "m3" not in name:
        return BGE_QUERY, ""
    return "", ""


def resolve_prefixes(cfg: EmbedderConfig) -> tuple[str, str]:
    auto_q, auto_p = auto_prefixes(cfg.model)
    q = auto_q if cfg.query_prefix == "auto" else (cfg.query_prefix or "")
    p = auto_p if cfg.passage_prefix == "auto" else (cfg.passage_prefix or "")
    return q, p


def passage_identity(cfg: EmbedderConfig) -> dict:
    """What determines passage vectors. The query prefix is deliberately left out, so
    changing only the query prefix reuses the passage embeddings."""
    _, p = resolve_prefixes(cfg)
    return {"model": cfg.model, "passage_prefix": p, "max_seq_length": cfg.max_seq_length}


def query_identity(cfg: EmbedderConfig) -> dict:
    q, _ = resolve_prefixes(cfg)
    return {**passage_identity(cfg), "query_prefix": q}


class HashEmbedder:
    """Feature-hashing bag of words and bigrams. Deterministic, instant, no downloads."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = _WORD.findall(text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        for f in feats:
            h = zlib.crc32(f.encode("utf-8"))
            vec[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(t.split()) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model: str, device: str | None = None, max_seq_length: int | None = None):
        # Windows without developer mode cannot create symlinks; the hub then copies files
        # and warns on every load. The copy is correct, so the warning is only noise.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as err:
            raise RuntimeError(
                f"Embedding model {model!r} needs sentence-transformers. "
                "Install it with: pip install 'ragshift[models]'"
            ) from err
        self.model = SentenceTransformer(model, device=device)
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        get_dim = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension
        )
        self.dim = int(get_dim())

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 2000,
        )
        return np.asarray(vecs, dtype=np.float32)

    def count_tokens(self, texts: list[str]) -> list[int]:
        tok = self.model.tokenizer
        out: list[int] = []
        for i in range(0, len(texts), 1024):
            batch = texts[i : i + 1024]
            # counting only: texts longer than the model limit are expected, so no warning
            ids = tok(batch, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            out.extend(len(x) for x in ids)
        return out


_LOADED: dict[tuple, Embedder] = {}


def load_embedder(cfg: EmbedderConfig) -> Embedder:
    """Load each model once per process."""
    key = (cfg.model, cfg.device, cfg.max_seq_length)
    if key not in _LOADED:
        if cfg.model == "hash" or cfg.model.startswith("hash:"):
            dim = int(cfg.model.split(":", 1)[1]) if ":" in cfg.model else 256
            _LOADED[key] = HashEmbedder(dim)
        else:
            _LOADED[key] = SentenceTransformerEmbedder(cfg.model, cfg.device, cfg.max_seq_length)
    return _LOADED[key]
