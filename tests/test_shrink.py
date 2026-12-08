import numpy as np
import pytest

from ragshift import ConfigError, parse_config, shrink
from ragshift.cache import Cache
from ragshift.data import Dataset
from ragshift.shrink.analysis import agreement_at_k
from ragshift.toy import toy_dataset


def cfg(**shrink_cfg):
    return parse_config(
        {
            "dataset": {"kind": "toy"},
            "baseline": {
                "chunker": {"strategy": "sentence", "size": 64, "overlap": 8},
                "embedder": {"model": "hash:512"},
                "retriever": {"kind": "faiss", "top_k": 5},
            },
            "gate": {"metric": "ndcg@5", "n_boot": 500},
            "shrink": shrink_cfg,
        }
    )


def test_agreement_at_k():
    ref = {"a": ["1", "2", "3", "4"], "b": ["1", "2"]}
    new = {"a": ["4", "3", "9", "8"], "b": ["2", "1"]}
    assert agreement_at_k(ref, new, ["a", "b"], 4).tolist() == [0.5, 1.0]


def test_shrink_config_is_validated():
    assert cfg().shrink.methods == ["float16", "int8", "binary+rescore", "binary"]
    assert cfg(methods=["int8", "INT8", "float32"]).shrink.methods == ["int8"]
    for bad in (["int4"], ["float32"], []):
        with pytest.raises(ConfigError):
            cfg(methods=bad)


def test_shrink_on_toy(tmp_path):
    res = shrink(cfg(price_per_gb_month=10.0, project_vectors=10_000_000), cache=Cache(tmp_path))
    assert {m.spec for m in res.methods} == {"binary", "binary+rescore", "int8", "float16"}
    sizes = [m.memory_bytes for m in res.methods]
    assert sizes == sorted(sizes)  # smallest index first
    by = {m.spec: m for m in res.methods}
    f16 = by["float16"]
    assert f16.agreement.mean() == pytest.approx(1.0)
    assert f16.verdict == "PASS" and f16.quality_verdict == "PASS"
    assert by["int8"].memory_bytes * 4 == res.reference_bytes
    assert by["binary"].memory_bytes * 32 == res.reference_bytes
    # the chosen method is the smallest one that passes
    assert res.chosen is not None and res.chosen.verdict == "PASS"
    assert all(m.verdict != "PASS" for m in res.methods if m.memory_bytes < res.chosen.memory_bytes)
    assert res.monthly_saving() == pytest.approx(res.saved_bytes / 1024**3 * 10.0)
    full, small = res.projected(res.chosen.method)
    assert full == 10_000_000 * 512 * 4


def test_shrink_without_labels(tmp_path):
    ds = toy_dataset()
    unlabelled = Dataset("toy-unlabelled", ds.corpus, ds.queries)
    res = shrink(cfg(methods=["int8"]), dataset=unlabelled, cache=Cache(tmp_path))
    m = res.methods[0]
    assert not res.has_labels and m.quality_verdict is None
    assert m.verdict == m.agreement_verdict
    assert 0.0 <= m.agreement_ci.lo <= m.agreement_ci.mean <= m.agreement_ci.hi <= 1.0


def test_hybrid_and_bm25(tmp_path):
    hybrid = cfg(methods=["binary"]).model_copy(deep=True)
    data = hybrid.model_dump()
    data["baseline"]["retriever"]["kind"] = "hybrid"
    data.pop("candidate")
    res = shrink(parse_config(data), cache=Cache(tmp_path))
    assert len(res.methods) == 1 and np.isfinite(res.methods[0].agreement).all()

    data["baseline"]["retriever"]["kind"] = "bm25"
    data["baseline"]["embedder"] = None
    with pytest.raises(ConfigError, match="nothing to shrink"):
        shrink(parse_config(data), cache=Cache(tmp_path))


def test_shrink_writes_report_and_verifiable_proof(tmp_path):
    import json

    from ragshift.proofcheck import verify_proof

    res = shrink(cfg(price_per_gb_month=1.0), cache=Cache(tmp_path / "c"), out_dir=tmp_path / "o")
    proof_path = tmp_path / "o" / "proof.json"
    md = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert md.startswith("## RAGShift shrink")
    data = json.loads(proof_path.read_text(encoding="utf-8"))
    assert data["kind"] == "shrink" and data["chosen"] == (res.chosen.spec if res.chosen else None)
    assert set(data["per_question"]["q01"]["agreement"]) == {m.spec for m in res.methods}
    assert verify_proof(proof_path).ok

    data["methods"][0]["verdict"] = "PASS" if data["methods"][0]["verdict"] != "PASS" else "BLOCK"
    proof_path.write_text(json.dumps(data), encoding="utf-8")
    assert not verify_proof(proof_path).ok


def test_projected_saving(tmp_path):
    res = shrink(
        cfg(price_per_gb_month=0.5, project_vectors=1_000_000), cache=Cache(tmp_path), write=False
    )
    full, small = res.projected(res.chosen.method)
    assert res.projected_monthly_saving() == pytest.approx((full - small) / 1024**3 * 0.5)
