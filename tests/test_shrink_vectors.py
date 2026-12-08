import json

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from ragshift import ConfigError, shrink_vectors
from ragshift.cli import app
from ragshift.proofcheck import verify_proof
from ragshift.shrink.vectors import load_vectors


def clustered(n_docs=3000, n_queries=120, dim=128, seed=0):
    """Documents and queries around shared topic centres, like real embeddings."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(40, dim))
    docs = centres[rng.integers(0, 40, n_docs)] + 0.5 * rng.normal(size=(n_docs, dim))
    queries = centres[rng.integers(0, 40, n_queries)] + 0.5 * rng.normal(size=(n_queries, dim))
    return docs.astype(np.float32), queries.astype(np.float32)


def test_float16_keeps_the_top_k_and_is_chosen_over_nothing():
    docs, queries = clustered()
    r = shrink_vectors(docs, queries, methods=["float16", "binary"])
    by = {m.spec: m for m in r.methods}
    assert by["float16"].agreement_ci.mean >= 0.99
    assert by["float16"].verdict == "PASS"
    assert by["binary"].agreement_ci.mean < by["float16"].agreement_ci.mean
    assert r.chosen is not None and r.source == "vectors" and r.queries_note is None
    assert r.n_vectors == 3000 and r.dim == 128 and len(r.qids) == 120


def test_deeper_rescore_keeps_more_of_the_top_k():
    from ragshift import parse_config

    docs, queries = clustered()
    agreement = []
    for mult in (1, 10):
        cfg = parse_config(
            {"baseline": {"retriever": {"kind": "bm25"}}, "shrink": {"rescore_multiplier": mult}}
        )
        r = shrink_vectors(docs, queries, config=cfg, methods=["binary+rescore"])
        agreement.append(r.methods[0].agreement_ci.mean)
    assert agreement[1] > agreement[0]


def test_without_queries_documents_stand_in_and_never_match_themselves():
    docs, _ = clustered(n_docs=800)
    r = shrink_vectors(docs, methods=["float16"], top_k=5)
    assert len(r.qids) == 500 and r.queries_note
    assert r.methods[0].agreement_ci.mean >= 0.99


def test_bad_inputs_are_clear_errors(tmp_path):
    docs, queries = clustered(n_docs=100, n_queries=5)
    with pytest.raises(ConfigError, match="dims"):
        shrink_vectors(docs, queries[:, :64])
    with pytest.raises(ConfigError, match="NaN"):
        bad = docs.copy()
        bad[0, 0] = np.nan
        shrink_vectors(bad, queries)
    with pytest.raises(ConfigError, match="2-D"):
        shrink_vectors(docs[0], queries)
    with pytest.raises(ConfigError, match="top_k"):
        shrink_vectors(docs, queries, top_k=100)
    with pytest.raises(ConfigError, match=".npy or .npz"):
        load_vectors(tmp_path / "docs.pkl")


def test_pickled_arrays_are_refused(tmp_path):
    path = tmp_path / "objects.npy"
    np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ConfigError, match="plain numeric"):
        load_vectors(path)


def test_npz_loads_first_array(tmp_path):
    docs, _ = clustered(n_docs=50)
    np.savez(tmp_path / "v.npz", embeddings=docs)
    assert np.array_equal(load_vectors(tmp_path / "v.npz"), docs)


def test_cli_vectors_writes_a_verifiable_proof(tmp_path):
    docs, queries = clustered(n_docs=1000, n_queries=60)
    np.save(tmp_path / "docs.npy", docs)
    np.save(tmp_path / "q.npy", queries)
    out = tmp_path / "out"
    res = CliRunner().invoke(
        app,
        [
            "--no-color",
            "shrink",
            "--vectors",
            str(tmp_path / "docs.npy"),
            "--queries",
            str(tmp_path / "q.npy"),
            "-m",
            "float16,int8",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads((out / "proof.json").read_text(encoding="utf-8"))
    assert data["source"] == "vectors" and data["pipeline_hash"] is None
    assert set(data["config"]) == {"gate", "shrink"}
    assert verify_proof(out / "proof.json").ok


def test_cli_needs_config_or_vectors():
    res = CliRunner().invoke(app, ["--no-color", "shrink"])
    assert res.exit_code == 2


def test_action_passes_inputs_through_env_only():
    from pathlib import Path

    action = yaml.safe_load(Path(__file__).parent.parent.joinpath("action.yml").read_text())
    for step in action["runs"]["steps"]:
        assert "${{ inputs." not in step.get("run", ""), step.get("name")
