"""What RAGShift reports must never overstate: claims, rounding, partial data, tampering."""

import io
import json
import zipfile

import numpy as np
import pytest

from ragshift import data as data_mod
from ragshift.attribution import attribute
from ragshift.cache import Cache, VectorStore
from ragshift.config import DatasetConfig
from ragshift.costs import ratio
from ragshift.data import DatasetError, load_dataset
from ragshift.proofcheck import verify_proof


def test_ratios_are_not_rounded_up():
    assert ratio(9.7, 6.5) == "1.5x"  # not "2x"
    assert ratio(100, 50) == "2x"
    assert ratio(9.7e6, 311.3e3) == "31x"
    assert ratio(1, 0) == "-"


def test_main_cause_needs_an_interval_that_excludes_zero():
    rng = np.random.default_rng(0)
    n = 200
    idx = rng.integers(0, n, size=(1000, n))
    noise = {m: rng.normal(0, 0.1, n) for m in range(4)}
    a = attribute(["chunker", "embedder"], noise, idx)
    assert a.main_cause is None  # pure noise: no component is blamed

    clear = {0: np.zeros(n), 1: np.full(n, -0.2), 2: np.zeros(n), 3: np.full(n, -0.2)}
    a = attribute(["chunker", "embedder"], clear, idx)
    assert a.main_cause is not None and a.main_cause.component == "chunker"


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def test_failed_download_leaves_no_partial_dataset(tmp_path, monkeypatch):
    broken = _zip({"demo/queries.jsonl": b"{}"})  # no corpus.jsonl
    monkeypatch.setattr(
        data_mod.urllib.request,
        "urlopen",
        lambda url, context=None, timeout=None: io.BytesIO(broken),
    )
    with pytest.raises(FileNotFoundError):
        data_mod.download_beir("demo", tmp_path)
    assert not (tmp_path / "beir" / "demo").exists()
    assert list((tmp_path / "beir").iterdir()) == []  # staging folder cleaned up


def test_partial_folder_from_an_old_run_is_replaced(tmp_path, monkeypatch):
    (tmp_path / "beir" / "demo").mkdir(parents=True)
    (tmp_path / "beir" / "demo" / "queries.jsonl").write_text("stale")
    good = _zip({"demo/corpus.jsonl": b'{"_id": "d1", "text": "hi"}\n'})
    monkeypatch.setattr(
        data_mod.urllib.request, "urlopen", lambda url, context=None, timeout=None: io.BytesIO(good)
    )
    folder = data_mod.download_beir("demo", tmp_path)
    assert (folder / "corpus.jsonl").exists() and not (folder / "queries.jsonl").exists()


def _folder(tmp_path, corpus: str, queries: str):
    (tmp_path / "corpus.jsonl").write_text(corpus, encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text(queries, encoding="utf-8")
    return DatasetConfig(kind="jsonl", path=str(tmp_path))


@pytest.mark.parametrize(
    ("corpus", "queries", "message"),
    [
        (
            '{"_id": "d1", "text": "a"}\n{"_id": "d1", "text": "b"}\n',
            '{"_id": "q", "text": "x"}',
            "duplicate document",
        ),
        ('{"text": "no id"}\n', '{"_id": "q", "text": "x"}', "no '_id'"),
        (
            '{"_id": "d1", "text": "a"}\nnot json\n',
            '{"_id": "q", "text": "x"}',
            ":2: not valid JSON",
        ),
        ('{"_id": "d1", "text": "a"}\n', '{"_id": "q"}\n{"_id": "q"}\n', "duplicate query"),
    ],
)
def test_bad_dataset_rows_are_errors_with_a_line_number(tmp_path, corpus, queries, message):
    with pytest.raises(DatasetError, match=message):
        load_dataset(_folder(tmp_path, corpus, queries))


def test_inconsistent_vector_store_is_ignored(tmp_path):
    path = tmp_path / "store.npz"
    np.savez(path, keys=np.zeros((3, 16), np.uint8), vectors=np.zeros((2, 4), np.float32))
    store = VectorStore(path, Cache(tmp_path))
    assert len(store) == 0  # never half-used: everything is recomputed


def test_verify_detects_edits_and_survives_odd_files(tmp_path):
    from ragshift.hashing import stable_hash

    data = {"kind": "run", "verdict": {"verdict": "PASS"}}
    data["proof_hash"] = stable_hash(data, length=64)
    p = tmp_path / "proof.json"
    p.write_text(json.dumps(data))
    assert verify_proof(p).ok
    data["verdict"]["verdict"] = "BLOCK"  # hand-edited verdict
    p.write_text(json.dumps(data))
    assert not verify_proof(p).ok
    p.write_text(json.dumps({"verdict": "PASS"}))  # malformed, not a crash
    assert verify_proof(p).verdict is None
