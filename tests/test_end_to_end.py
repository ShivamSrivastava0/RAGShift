"""End to end on the built-in toy corpus with the hashing embedder (no downloads)."""

import json

import pytest
from typer.testing import CliRunner

from ragshift import ConfigError, parse_config, preview, run
from ragshift.cache import Cache
from ragshift.cli import app

BASE = {
    "chunker": {"strategy": "sentence", "size": 64, "overlap": 8},
    "embedder": {"model": "hash:512"},
    "retriever": {"kind": "hybrid", "top_k": 10},
}


def make(candidate, **extra):
    data = {
        "dataset": {"kind": "toy"},
        "baseline": BASE,
        "candidate": candidate,
        "gate": {"metric": "ndcg@10", "margin": 0.02, "n_boot": 500},
        "costs": {"measure_latency": False},
        "cache_dir": "unused",
    }
    data.update(extra)
    return parse_config(data)


def test_candidate_inherits_from_baseline():
    cfg = make({"retriever": {"top_k": 5}})
    assert cfg.candidate.retriever.top_k == 5
    assert cfg.candidate.retriever.kind == "hybrid"
    assert cfg.candidate.embedder.model == "hash:512"


def test_typo_fails_immediately():
    with pytest.raises(ConfigError, match="chunkr"):
        make({"chunkr": {"size": 32}})
    with pytest.raises(ConfigError, match="overlap"):
        make({"chunker": {"size": 16, "overlap": 16}})


def test_identical_setups_pass(tmp_path):
    res = run(make({}), cache=Cache(tmp_path), write=False)
    assert res.shadow.components == []
    assert res.verdict == "PASS"
    assert res.preview.n_changed == 0


def test_only_top_k_change_rebuilds_no_index(tmp_path):
    cache = Cache(tmp_path)
    res = run(make({"retriever": {"top_k": 3}}), cache=cache, write=False, do_recommend=False)
    assert res.shadow.components == ["top_k"]
    assert cache.builds["embeddings"] == 1
    assert cache.builds["index"] == 2  # one dense + one BM25 index for the hybrid retriever
    assert cache.builds["results"] == 1  # one search shared by both top_k values


def test_full_run_writes_proof_and_blames(tmp_path):
    cand = {
        "chunker": {"strategy": "fixed", "size": 12, "overlap": 0},
        "embedder": {"model": "hash:64"},
        "retriever": {"top_k": 3},
    }
    cache = Cache(tmp_path / "c")
    res = run(make(cand), cache=cache, out_dir=tmp_path / "out")
    assert res.shadow.components == ["chunker", "embedder", "top_k"]
    assert len(res.shadow.setups) == 8
    # 2 chunkers x 2 embedders = 4 dense indexes (+ 2 BM25), not 8
    assert cache.builds["embeddings"] == 4
    shares = sum(s.value for s in res.attribution.shares)
    assert shares == pytest.approx(res.diff.mean)
    proof = json.loads((tmp_path / "out" / "proof.json").read_text())
    assert proof["verdict"]["verdict"] == res.verdict
    assert len(proof["per_question"]) == 20
    assert (tmp_path / "out" / "report.md").read_text().startswith("## RAGShift")
    assert res.recommendation is not None and res.recommendation.chosen is not None

    # rerun hits the disk cache: nothing is embedded or searched again
    cache2 = Cache(tmp_path / "c")
    res2 = run(make(cand), cache=cache2, write=False)
    assert cache2.builds["vectors"] == 0
    assert cache2.builds["results"] == 0
    assert res2.diff.mean == pytest.approx(res.diff.mean)


def test_preview_without_labels(tmp_path):
    pv = preview(make({"embedder": {"model": "hash:32"}}), cache=Cache(tmp_path))
    assert pv.n_queries == 20
    assert 0 <= pv.mean_jaccard <= 1


def test_bm25_and_dense(tmp_path):
    res = run(
        make({"retriever": {"kind": "bm25"}}),
        cache=Cache(tmp_path),
        write=False,
        do_recommend=False,
    )
    assert res.shadow.components == ["retriever"]
    assert res.scores["baseline"].mean() > 0.5


def test_cli_run_and_exit_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--toy"]).exit_code == 0
    result = runner.invoke(app, ["run", "ragshift.yaml"])
    assert result.exit_code in (0, 1)
    assert any(f" {v} " in result.output for v in ("PASS", "WARN", "BLOCK", "INCONCLUSIVE"))
    assert "Who caused it" in result.output

    as_json = runner.invoke(app, ["run", "ragshift.yaml", "--json", "--out", "o"])
    proof = json.loads(as_json.stdout)
    assert proof["verdict"]["exit_code"] == as_json.exit_code

    shrunk = runner.invoke(app, ["--quiet", "shrink", "ragshift.yaml", "-m", "int8,binary"])
    assert shrunk.exit_code in (0, 1) and "kept@10" in shrunk.output
    assert runner.invoke(app, ["shrink", "ragshift.yaml", "-m", "int4"]).exit_code == 2
    assert runner.invoke(app, ["doctor"]).exit_code == 0
    assert runner.invoke(app, ["verify", "o/proof.json"]).exit_code == 0
    shrink_json = runner.invoke(app, ["shrink", "ragshift.yaml", "--json", "--out", "s"])
    assert json.loads(shrink_json.stdout)["kind"] == "shrink"
    assert runner.invoke(app, ["verify", "s/proof.json"]).exit_code == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("baseline: {embedder: {model: hash}}\ncandidate: {retriver: {}}\n")
    assert runner.invoke(app, ["run", str(bad)]).exit_code == 2


def test_shuffled_document_order_is_a_true_no_op(tmp_path):
    for kind in ("faiss", "bm25", "hybrid"):
        cfg = make({"chunker": {"shuffle_seed": 13}, "retriever": {"kind": kind}})
        cfg = parse_config(
            {**cfg.model_dump(), "baseline": {**BASE, "retriever": {"kind": kind, "top_k": 10}}}
        )
        res = run(cfg, cache=Cache(tmp_path / kind), write=False, do_recommend=False)
        assert res.preview.n_changed == 0, kind
        assert res.diff.mean == 0.0 and res.verdict == "PASS"


def test_benches_run_on_toy(tmp_path):
    from ragshift.bench.migrationbench import SCENARIOS, bench_markdown, run_bench
    from ragshift.bench.shrinkbench import run_shrinkbench, shrinkbench_markdown

    noop = [s for s in SCENARIOS if s.fault is None]
    rows = run_bench(
        {"kind": "toy"}, "hash:256", "hash:32", cache_dir=str(tmp_path), scenarios=noop
    )
    assert rows[0].verdict == "PASS" and "no-op" in bench_markdown(rows, "toy")

    srows = run_shrinkbench(("toy",), "hash:256", ("int8", "binary"), cache_dir=str(tmp_path))
    assert {r.spec for r in srows} == {"int8", "binary"}
    assert "same ship" in shrinkbench_markdown(srows, "hash:256")
