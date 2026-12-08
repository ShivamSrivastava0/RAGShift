"""Dataset loading: BEIR datasets (downloaded once), a JSONL folder, or the built-in toy corpus.

A dataset is a corpus (doc_id -> text), queries (qid -> text) and relevance labels
(qid -> doc_id -> grade). Labels are optional for `ragshift preview`.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import ssl
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ragshift.config import DatasetConfig
from ragshift.hashing import stable_hash

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass
class Dataset:
    name: str
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def qids(self) -> list[str]:
        return sorted(self.queries)

    @property
    def has_labels(self) -> bool:
        return bool(self.qrels)

    def fingerprint(self) -> str:
        return stable_hash({"corpus": self.corpus, "queries": self.queries, "qrels": self.qrels})


def data_home() -> Path:
    return Path(os.environ.get("RAGSHIFT_DATA", Path.home() / ".cache" / "ragshift"))


def load_dataset(cfg: DatasetConfig) -> Dataset:
    if cfg.kind == "toy":
        from ragshift.toy import toy_dataset

        ds = toy_dataset()
        return _finalize(ds.name, ds.corpus, ds.queries, ds.qrels, cfg.max_queries)
    if cfg.kind == "beir":
        folder = download_beir(cfg.name or "")
        return _load_folder(folder, cfg.name or folder.name, cfg.split, cfg.max_queries)
    folder = Path(cfg.path or "")
    if not folder.is_dir():
        raise FileNotFoundError(f"dataset.path is not a folder: {folder}")
    return _load_folder(folder, folder.name, cfg.split, cfg.max_queries)


def _load_folder(folder: Path, name: str, split: str, max_queries: int | None) -> Dataset:
    """Read the BEIR layout: corpus.jsonl, queries.jsonl, qrels/<split>.tsv (or qrels.tsv)."""
    corpus: dict[str, str] = {}
    for row in _read_jsonl(folder / "corpus.jsonl"):
        doc_id = str(row.get("_id", row.get("id")))
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        corpus[doc_id] = f"{title}. {text}" if title else text
    queries = {
        str(row.get("_id", row.get("id"))): (row.get("text") or "").strip()
        for row in _read_jsonl(folder / "queries.jsonl")
    }
    qrels: dict[str, dict[str, int]] = {}
    for candidate in (folder / "qrels" / f"{split}.tsv", folder / "qrels.tsv"):
        if candidate.exists():
            qrels = _read_qrels(candidate)
            break
    return _finalize(name, corpus, queries, qrels, max_queries)


def _finalize(
    name: str,
    corpus: dict[str, str],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    max_queries: int | None,
) -> Dataset:
    if qrels:
        # Keep only queries with at least one relevant document that exists in the corpus.
        qrels = {
            q: {d: g for d, g in rels.items() if d in corpus}
            for q, rels in qrels.items()
            if q in queries
        }
        qrels = {q: rels for q, rels in qrels.items() if any(g > 0 for g in rels.values())}
        queries = {q: queries[q] for q in qrels}
    qids = sorted(queries)
    if max_queries is not None:
        qids = qids[:max_queries]
    queries = {q: queries[q] for q in qids}
    qrels = {q: qrels[q] for q in qids if q in qrels}
    if not corpus:
        raise ValueError(f"dataset {name!r} has an empty corpus")
    if not queries:
        raise ValueError(f"dataset {name!r} has no usable queries")
    return Dataset(name=name, corpus=corpus, queries=queries, qrels=qrels)


def _read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if len(row) < 3 or row[0] == "query-id":
                continue
            qid, doc_id, grade = row[0], row[1], row[-1]
            try:
                qrels.setdefault(qid, {})[doc_id] = int(float(grade))
            except ValueError:
                continue
    return qrels


def _ssl_context() -> ssl.SSLContext:
    """Verify certificates against the operating system's trust store when possible.

    Python's bundled certificates cannot always complete a server's chain (the BEIR host
    is one such case); the OS store usually can. Verification is never turned off.
    """
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def download_beir(name: str, root: Path | None = None) -> Path:
    """Download and unpack a BEIR dataset once; later calls reuse the local copy."""
    root = (root or data_home()) / "beir"
    target = root / name
    if (target / "corpus.jsonl").exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    url = BEIR_URL.format(name=name)
    print(f"Downloading BEIR dataset {name!r} from {url} ...")
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / f"{name}.zip"
        with urllib.request.urlopen(url, context=_ssl_context()) as resp, zpath.open("wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(zpath) as zf:
            dest = root.resolve()
            for member in zf.namelist():
                resolved = (dest / member).resolve()
                if not resolved.is_relative_to(dest):
                    raise ValueError(f"unsafe path in archive: {member}")
            zf.extractall(dest)
    if not (target / "corpus.jsonl").exists():
        raise FileNotFoundError(f"downloaded archive did not contain {name}/corpus.jsonl")
    return target
