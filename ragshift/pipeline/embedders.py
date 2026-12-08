"""Embedders: a sentence-transformers wrapper with correct query/passage prefixes, and a
dependency-free hashing embedder for tests and offline demos (model name "hash" or "hash:<dim>").
"""

from __future__ import annotations

import os
import re
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import numpy as np

from ragshift.config import EmbedderConfig

BGE_QUERY = "Represent this sentence for searching relevant passages: "

_WORD = re.compile(r"\w+")


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray: ...

    max_tokens: int | None
    device: str

    def count_tokens(self, texts: list[str], special: bool = False) -> list[int]: ...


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
    ident = {"model": cfg.model, "passage_prefix": p, "max_seq_length": cfg.max_seq_length}
    if cfg.revision:  # only when pinned, so unpinned cache keys stay as they were
        ident["revision"] = cfg.revision
    return ident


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

    max_tokens: int | None = None  # bag of words: no length limit
    device = "cpu"

    def count_tokens(self, texts: list[str], special: bool = False) -> list[int]:
        return [len(t.split()) for t in texts]


@contextmanager
def _quiet_hub() -> Iterator[None]:
    """Hide library chatter while a model loads (weight-loading bars, hub notices).

    Errors still surface. Verbosity is restored afterwards, so library users keep their
    own logging settings.
    """
    import logging

    names = ("transformers", "huggingface_hub", "sentence_transformers")
    levels = {n: logging.getLogger(n).level for n in names}
    for n in names:
        logging.getLogger(n).setLevel(logging.ERROR)
    hub_bars = tf_bars = None
    try:
        from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars

        hub_bars = are_progress_bars_disabled()
        disable_progress_bars()
    except ImportError:
        pass
    try:
        from transformers.utils import logging as tf_logging

        tf_bars = tf_logging.is_progress_bar_enabled()
        tf_logging.disable_progress_bar()
        tf_level = tf_logging.get_verbosity()
        tf_logging.set_verbosity_error()
    except ImportError:
        tf_logging = None
    try:
        yield
    finally:
        for n, level in levels.items():
            logging.getLogger(n).setLevel(level)
        if hub_bars is False:
            from huggingface_hub.utils import enable_progress_bars

            enable_progress_bars()
        if tf_logging is not None:
            tf_logging.set_verbosity(tf_level)
            if tf_bars:
                tf_logging.enable_progress_bar()


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model: str,
        device: str | None = None,
        max_seq_length: int | None = None,
        revision: str | None = None,
    ):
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
        with _quiet_hub():
            # Local copy first: no network round trip when the model is already downloaded.
            # The cached snapshot is the one the hub's ref points to, and its commit is
            # recorded in every proof (see model_commit).
            try:
                self.model = SentenceTransformer(
                    model, device=device, revision=revision, local_files_only=True
                )
            except Exception:  # noqa: BLE001 - not cached yet (or incomplete): download
                self.model = SentenceTransformer(model, device=device, revision=revision)
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        limit = getattr(self.model, "max_seq_length", None)
        self.max_tokens: int | None = int(limit) if limit else None
        self.device = str(getattr(self.model, "device", "cpu"))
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

    def count_tokens(self, texts: list[str], special: bool = False) -> list[int]:
        """Tokens per text, without truncation. `special=True` includes the special tokens
        the model adds (what counts against max_seq_length)."""
        tok = self.model.tokenizer
        out: list[int] = []
        for i in range(0, len(texts), 1024):
            batch = texts[i : i + 1024]
            # counting only: texts longer than the model limit are expected, so no warning
            ids = tok(batch, add_special_tokens=special, truncation=False, verbose=False)[
                "input_ids"
            ]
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
            _LOADED[key] = SentenceTransformerEmbedder(
                cfg.model, cfg.device, cfg.max_seq_length, cfg.revision
            )
    return _LOADED[key]


_HEX40 = re.compile(r"^[0-9a-f]{40}$")


def model_commit(cfg: EmbedderConfig) -> str | None:
    """The exact Hugging Face commit of the model's weights, read from the local hub cache
    (no network, no model load). None for the hashing embedder or an unknown model."""
    if cfg.model == "hash" or cfg.model.startswith("hash:"):
        return None
    if cfg.revision and _HEX40.match(cfg.revision):
        return cfg.revision
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return None
    folder = Path(HF_HUB_CACHE) / ("models--" + cfg.model.replace("/", "--"))
    ref = folder / "refs" / (cfg.revision or "main")
    try:
        commit = ref.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return commit if _HEX40.match(commit) else None
