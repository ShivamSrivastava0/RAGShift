"""Fixed-size and sentence-aware chunking, with overlap and a chunk -> document map.

Sizes are counted in whitespace tokens so chunking does not depend on any model's
tokenizer: the same chunker config gives the same chunks for every embedder.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import numpy as np

from ragshift.config import ChunkerConfig

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class ChunkSet:
    """All chunks of a corpus. Chunks of one document are contiguous."""

    doc_ids: list[str]  # documents in index order; each has at least one chunk
    texts: list[str]  # chunk texts
    owner: np.ndarray  # chunk index -> position in doc_ids
    starts: np.ndarray  # position of each document's first chunk (for np.maximum.reduceat)
    n_tokens: np.ndarray  # whitespace tokens per chunk

    def __len__(self) -> int:
        return len(self.texts)


def fixed_chunks(text: str, size: int, overlap: int) -> list[list[str]]:
    words = text.split()
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + size])
        if start + size >= len(words):
            break
    return out


def sentence_chunks(text: str, size: int, overlap: int) -> list[list[str]]:
    """Pack whole sentences into chunks of at most `size` tokens.

    Overlap carries the trailing sentences of the previous chunk (up to `overlap`
    tokens) into the next one. A sentence longer than `size` is split into pieces.
    """
    units: list[list[str]] = []
    for sentence in _SENTENCE_END.split(text.strip()):
        words = sentence.split()
        if len(words) > size:
            units.extend(words[i : i + size] for i in range(0, len(words), size))
        elif words:
            units.append(words)

    chunks: list[list[list[str]]] = []
    current: list[list[str]] = []
    current_len = 0
    for unit in units:
        if current and current_len + len(unit) > size:
            chunks.append(current)
            carry: list[list[str]] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev)
            while carry and carried + len(unit) > size:
                carried -= len(carry[0])
                carry.pop(0)
            current, current_len = carry, carried
        current.append(unit)
        current_len += len(unit)
    if current:
        chunks.append(current)
    return [[w for unit in chunk for w in unit] for chunk in chunks]


def chunk_text(text: str, cfg: ChunkerConfig) -> list[list[str]]:
    if cfg.strategy == "fixed":
        return fixed_chunks(text, cfg.size, cfg.overlap)
    return sentence_chunks(text, cfg.size, cfg.overlap)


def chunk_corpus(corpus: dict[str, str], cfg: ChunkerConfig) -> ChunkSet:
    order = list(corpus)
    if cfg.shuffle_seed is not None:
        random.Random(cfg.shuffle_seed).shuffle(order)  # noqa: S311 (seeded test shuffle)
    doc_ids: list[str] = []
    texts: list[str] = []
    owner: list[int] = []
    starts: list[int] = []
    n_tokens: list[int] = []
    for doc_id in order:
        pieces = chunk_text(corpus[doc_id], cfg)
        if not pieces:
            continue
        starts.append(len(texts))
        for words in pieces:
            texts.append(" ".join(words))
            owner.append(len(doc_ids))
            n_tokens.append(len(words))
        doc_ids.append(doc_id)
    return ChunkSet(
        doc_ids=doc_ids,
        texts=texts,
        owner=np.asarray(owner, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        n_tokens=np.asarray(n_tokens, dtype=np.int64),
    )
