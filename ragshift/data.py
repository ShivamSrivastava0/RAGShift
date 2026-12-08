"""Dataset loading: BEIR datasets (downloaded once), a JSONL folder, or the built-in toy corpus.

A dataset is a corpus (doc_id -> text), queries (qid -> text) and relevance labels
(qid -> doc_id -> grade). Labels are optional for `ragshift preview`.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import ssl
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ragshift.config import DatasetConfig
from ragshift.hashing import stable_hash


class DatasetError(ValueError):
    """A dataset that cannot be used as given, with a message naming the file and line."""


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
    for line, row in _read_jsonl(folder / "corpus.jsonl"):
        doc_id = _row_id(row, folder / "corpus.jsonl", line)
        if doc_id in corpus:
            raise DatasetError(
                f"{folder / 'corpus.jsonl'}:{line}: duplicate document id {doc_id!r}"
            )
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        corpus[doc_id] = f"{title}. {text}" if title else text
    queries: dict[str, str] = {}
    for line, row in _read_jsonl(folder / "queries.jsonl"):
        qid = _row_id(row, folder / "queries.jsonl", line)
        if qid in queries:
            raise DatasetError(f"{folder / 'queries.jsonl'}:{line}: duplicate query id {qid!r}")
        queries[qid] = (row.get("text") or "").strip()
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
        raise DatasetError(f"dataset {name!r} has an empty corpus")
    if not queries:
        raise DatasetError(f"dataset {name!r} has no usable queries")
    return Dataset(name=name, corpus=corpus, queries=queries, qrels=qrels)


def _row_id(row: dict, path: Path, line: int) -> str:
    value = row.get("_id", row.get("id"))
    if value is None or str(value).strip() == "":
        raise DatasetError(f"{path}:{line}: row has no '_id' (or 'id')")
    return str(value)


def _read_jsonl(path: Path) -> Iterator[tuple[int, dict]]:
    """(line number, object) for every non-empty line; malformed lines are errors."""
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    with path.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as err:
                raise DatasetError(f"{path}:{number}: not valid JSON ({err.msg})") from None
            if not isinstance(row, dict):
                raise DatasetError(f"{path}:{number}: expected a JSON object")
            yield number, row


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


BEIR_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
MAX_DOWNLOAD_BYTES = 4 * 1024**3  # largest BEIR zip is ~1 GB
MAX_UNPACKED_BYTES = 16 * 1024**3  # guards against zip bombs
TIMEOUT_S = 60


def download_beir(name: str, root: Path | None = None) -> Path:
    """Download and unpack a BEIR dataset once; later calls reuse the local copy.

    The name must be a plain BEIR id (it becomes part of a URL and a folder name), the
    download and the unpacked size are capped, every archive path must stay inside the
    data folder, and TLS is always verified.
    """
    if not BEIR_NAME.match(name):
        raise DatasetError(f"not a BEIR dataset name: {name!r} (expected e.g. 'scifact')")
    root = (root or data_home()) / "beir"
    target = root / name
    if (target / "corpus.jsonl").exists():
        return target

    root.mkdir(parents=True, exist_ok=True)
    url = BEIR_URL.format(name=name)
    # stderr, so `--json` output on stdout stays valid JSON
    print(f"Downloading BEIR dataset {name!r} from {url} ...", file=sys.stderr)
    # Download and unpack in a staging folder next to the target, then move the finished
    # folder into place in one step: an interrupted run never leaves a half-written
    # corpus that a later run would silently use.
    with tempfile.TemporaryDirectory(dir=root, prefix=f".{name}-") as tmp:
        zpath = Path(tmp) / f"{name}.zip"
        ctx = _ssl_context()
        with (
            urllib.request.urlopen(url, context=ctx, timeout=TIMEOUT_S) as resp,  # noqa: S310
            zpath.open("wb") as out,
        ):
            _copy_capped(resp, out, MAX_DOWNLOAD_BYTES)
        staging = (Path(tmp) / "unpacked").resolve()
        staging.mkdir()
        with zipfile.ZipFile(zpath) as zf:
            total = 0
            for info in zf.infolist():
                resolved = (staging / info.filename).resolve()
                if not resolved.is_relative_to(staging):
                    raise DatasetError(f"unsafe path in archive: {info.filename}")
                total += info.file_size
            if total > MAX_UNPACKED_BYTES:
                raise DatasetError(f"archive unpacks to {total} bytes, over the safety limit")
            zf.extractall(staging)
        unpacked = staging / name
        if not (unpacked / "corpus.jsonl").exists():
            raise FileNotFoundError(f"downloaded archive did not contain {name}/corpus.jsonl")
        if target.exists():  # a partial folder from an older, interrupted version
            shutil.rmtree(target)
        os.replace(unpacked, target)
    return target


def _copy_capped(src, dst, limit: int, chunk: int = 1 << 20) -> None:
    copied = 0
    while block := src.read(chunk):
        copied += len(block)
        if copied > limit:
            raise DatasetError(f"download is larger than {limit} bytes; refusing to continue")
        dst.write(block)
