import numpy as np
import pytest

from ragshift.shrink.methods import (
    CompressedIndex,
    Int8Codes,
    Method,
    SpecError,
    parse_method,
    truncate,
)


def unit(rng, n, d):
    v = rng.standard_normal((n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return unit(rng, 500, 64), unit(rng, 20, 64)


@pytest.mark.parametrize(
    "spec, method",
    [
        ("int8", Method("int8")),
        ("binary+rescore", Method("binary", rescore=True)),
        ("rescore+binary", Method("binary", rescore=True)),
        ("dims:256+int8", Method("int8", dims=256)),
        (" Float16 ", Method("float16")),
        ("float32", Method()),
    ],
)
def test_parse(spec, method):
    assert parse_method(spec) == method
    assert parse_method(method.spec) == method  # spec round-trips


@pytest.mark.parametrize(
    "spec", ["", "int4", "int8+binary", "int8+rescore", "dims:4", "dims:64+dims:32", "pq"]
)
def test_parse_rejects(spec):
    with pytest.raises(SpecError):
        parse_method(spec)


def test_bytes_per_vector():
    assert Method().bytes_per_vector(384) == 1536
    assert Method("float16").bytes_per_vector(384) == 768
    assert Method("int8").bytes_per_vector(384) == 384
    assert Method("binary").bytes_per_vector(384) == 48
    assert Method("binary").bytes_per_vector(100) == 13  # padded to whole bytes
    assert Method("binary", rescore=True).disk_bytes_per_vector(384) == 48 + 384
    assert Method("int8", dims=128).bytes_per_vector(384) == 128
    assert Method(dims=1024).bytes_per_vector(384) == 1536  # cannot grow


def test_reference_is_exact(data):
    v, q = data
    assert np.allclose(CompressedIndex(Method(), v).chunk_scores(q), q @ v.T)


def test_full_dims_truncation_is_identity(data):
    v, _ = data
    assert np.array_equal(truncate(v, 64), v)
    t = truncate(v, 16)
    assert t.shape == (500, 16)
    assert np.allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-5)


def test_int8_error_is_within_half_a_step(data):
    v, _ = data
    codes = Int8Codes.fit(v)
    err = np.abs(codes.decode() - v)
    assert np.all(err <= codes.scale / 2 + 1e-6)


def test_int8_scores_match_decoded_vectors(data):
    v, q = data
    codes = Int8Codes.fit(v)
    assert np.allclose(codes.scores(q), q @ codes.decode().T, atol=1e-4)


def test_binary_scores_are_dims_minus_twice_hamming(data):
    v, q = data
    idx = CompressedIndex(Method("binary"), v)
    hamming = ((q > 0)[:, None, :] != (v > 0)[None, :, :]).sum(axis=2)
    assert np.array_equal(idx.chunk_scores(q), v.shape[1] - 2 * hamming)
    assert idx.memory_bytes == 500 * 8


def test_rescore_with_full_shortlist_equals_int8(data):
    v, q = data
    full = CompressedIndex(Method("binary", rescore=True), v, rescore_candidates=500)
    int8 = CompressedIndex(Method("int8"), v)
    assert np.allclose(full.chunk_scores(q), int8.chunk_scores(q), atol=1e-4)


def test_rescore_keeps_shortlist_only(data):
    v, q = data
    idx = CompressedIndex(Method("binary", rescore=True), v, rescore_candidates=10)
    s = idx.chunk_scores(q)
    assert np.all((s > -1e8).sum(axis=1) == 10)


def test_quality_ordering_on_random_vectors(data):
    """Recall of the exact top 10 should not increase as compression gets harsher."""
    v, q = data
    exact = np.argsort(-(q @ v.T), axis=1)[:, :10]

    def recall(spec):
        s = CompressedIndex(parse_method(spec), v).chunk_scores(q)
        top = np.argsort(-s, axis=1)[:, :10]
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact, top, strict=True)])

    r = {m: recall(m) for m in ["float16", "int8", "binary+rescore", "binary"]}
    assert r["float16"] >= 0.99  # near-ties at rank 10 may swap
    assert r["int8"] >= 0.9
    assert r["binary+rescore"] >= r["binary"]
