import json

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from ragshift import ConfigError, Index, build, load_config, parse_config, tune
from ragshift.cli import app
from ragshift.engine import Engine
from ragshift.proofcheck import verify_proof
from ragshift.shrink.analysis import compressed_rankings
from ragshift.shrink.methods import parse_method
from ragshift.tune import TunedSetup, grid, mark_frontier


def config(tmp_path, **extra):
    data = {
        "dataset": {"kind": "toy"},
        "baseline": {"chunker": {"size": 32}, "embedder": {"model": "hash:64"}},
        "gate": {"n_boot": 500},
        "cache_dir": str(tmp_path / "cache"),
    }
    data.update(extra)
    return parse_config(data)


GRID = {
    "chunkers": [{"size": 16}, {"size": 32}],
    "embedders": [{"model": "hash:64"}, {"model": "hash:128"}],
    "retrievers": [{"kind": "faiss"}, {"kind": "bm25"}, {"kind": "hybrid"}],
    "compression": ["float32", "int8", "binary+rescore"],
}


def test_grid_puts_the_baseline_first_and_drops_duplicates(tmp_path):
    plan = grid(config(tmp_path, tune=GRID))
    assert plan[0][0].chunker.size == 32 and plan[0][1].is_reference
    # bm25 has no vectors: one setup per chunker, not one per embedder x compression
    bm25 = [p for p, _ in plan if p.retriever.kind == "bm25"]
    assert len(bm25) == 2
    keys = [(p.model_dump_json(), m.spec) for p, m in plan]
    assert len(keys) == len(set(keys))
    # 2 chunkers x 2 embedders x 2 dense kinds x 3 compressions + 2 bm25
    assert len(plan) == 2 * 2 * 2 * 3 + 2


def test_an_embedder_option_replaces_the_baseline_embedder(tmp_path):
    cfg = config(
        tmp_path,
        baseline={"embedder": {"model": "hash:64", "query_prefix": "q: "}},
        tune={"embedders": [{"model": "hash:128"}]},
    )
    p, _ = grid(cfg)[1]
    assert p.embedder.model == "hash:128" and p.embedder.query_prefix == "auto"


def test_grid_too_large_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="max_setups"):
        grid(config(tmp_path, tune={**GRID, "max_setups": 5}))


def test_bad_compression_in_tune_is_rejected():
    with pytest.raises(ConfigError, match="int4"):
        parse_config(
            {"baseline": {"embedder": {"model": "hash"}}, "tune": {"compression": ["int4"]}}
        )


def test_frontier():
    def s(size, score):
        return TunedSetup("x", None, None, 1, 1, size, 0.0, np.zeros(1), tune_mean=score)

    a, b, c, d = s(10, 0.9), s(5, 0.8), s(20, 0.85), s(5, 0.8)
    mark_frontier([a, b, c, d])
    assert a.frontier and not c.frontier
    assert b.frontier and d.frontier  # ties dominate neither


def test_tune_picks_the_smallest_setup_as_good_as_the_best(tmp_path):
    r = tune(config(tmp_path, tune=GRID), write=False)
    assert r.baseline.is_baseline and r.best.tune_mean == max(s.tune_mean for s in r.setups)
    assert r.pick.as_good_as_best
    smaller = [s for s in r.setups if s.as_good_as_best and s.index_bytes < r.pick.index_bytes]
    assert not smaller
    assert r.n_tune + r.n_held == len(r.qids)
    # the held-out check is the only thing that decides whether to switch
    assert (r.chosen is r.pick) == (r.held_verdict == "PASS")


def test_tune_needs_labels(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "corpus.jsonl").write_text('{"_id": "d1", "text": "a b c"}\n', encoding="utf-8")
    (folder / "queries.jsonl").write_text('{"_id": "q1", "text": "a"}\n', encoding="utf-8")
    cfg = config(tmp_path, dataset={"kind": "jsonl", "path": str(folder)})
    with pytest.raises(ConfigError, match="labels"):
        tune(cfg, write=False)


def test_tune_writes_a_tuned_yaml_that_loads_and_a_proof_that_verifies(tmp_path):
    r = tune(config(tmp_path, tune=GRID), out_dir=tmp_path / "t")
    tuned = load_config(tmp_path / "t" / "tuned.yaml")
    assert tuned.build.compression == r.chosen.compression
    assert tuned.baseline.retriever.kind == r.chosen.pipeline.retriever.kind
    assert tuned.baseline.chunker.size == r.chosen.pipeline.chunker.size
    check = verify_proof(tmp_path / "t" / "proof.json")
    assert check.ok and check.kind == "tune"
    assert "held-out" in (tmp_path / "t" / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", ["faiss", "hybrid", "bm25"])
@pytest.mark.parametrize(
    "comp", ["float32", "float16", "int8", "binary", "binary+rescore", "dims:32+int8"]
)
def test_built_index_returns_exactly_the_measured_rankings(tmp_path, kind, comp):
    cfg = config(
        tmp_path,
        baseline={
            "chunker": {"size": 16},
            "embedder": {"model": "hash:64"},
            "retriever": {"kind": kind, "top_k": 5},
        },
    )
    out = tmp_path / "idx"
    b = build(cfg, out, compression=comp)
    idx = Index.load(out)
    eng = Engine(cfg)
    m = parse_method(comp)
    if kind == "bm25" or m.is_reference:
        ref = eng.rank(cfg.baseline)
    else:
        ref = compressed_rankings(eng, cfg.baseline, m)
    got = idx.search(eng.query_texts)
    assert [[h.doc_id for h in hits] for hits in got] == [ref[q] for q in eng.qids]
    assert b.compression == ("float32" if kind == "bm25" else m.spec)
    hit = idx.search("caffeine", k=2)[0]
    assert hit.text in idx.chunks.texts and hit.doc_id in idx.chunks.doc_ids


def test_load_catches_changed_files_and_never_unpickles(tmp_path):
    out = tmp_path / "idx"
    build(config(tmp_path), out, compression="int8")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) == {"chunks.jsonl", "vectors.npz"}
    with (out / "chunks.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"doc": "x", "text": "planted"}\n')
    with pytest.raises(ValueError, match="changed since"):
        Index.load(out)
    with pytest.raises(ValueError, match="not a RAGShift index"):
        Index.load(tmp_path)


def test_cli_tune_build_search(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = {
        "dataset": {"kind": "toy"},
        "baseline": {"chunker": {"size": 32}, "embedder": {"model": "hash:64"}},
        "tune": {
            "retrievers": [{"kind": "faiss"}, {"kind": "hybrid"}],
            "compression": ["float32", "int8"],
        },
        "gate": {"n_boot": 300},
    }
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    runner = CliRunner()
    res = runner.invoke(app, ["tune", "r.yaml", "--out", "t"])
    assert res.exit_code == 0, res.output
    assert "Tried" in res.output and "tuned.yaml" in res.output
    assert runner.invoke(app, ["verify", "t/proof.json"]).exit_code == 0
    res = runner.invoke(app, ["build", "t/tuned.yaml", "--out", "idx"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["search", "idx", "how do volcanoes erupt", "-k", "3", "--json"])
    assert res.exit_code == 0, res.output
    hits = json.loads(res.output)
    assert len(hits) == 3 and hits[0]["doc_id"].startswith("v")
    assert runner.invoke(app, ["build", "r.yaml", "-c", "int4"]).exit_code == 2
    assert runner.invoke(app, ["search", "nowhere", "q"]).exit_code == 2
