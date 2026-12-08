import numpy as np
import pytest

from ragshift.cache import ARRAYS, JSON, Cache, VectorStore, text_key


def fake_encoder(calls):
    def encode(texts):
        calls.append(list(texts))
        return np.stack([np.full(4, len(t), dtype=np.float32) for t in texts])

    return encode


def test_vector_store_embeds_each_text_once(tmp_path):
    calls = []
    store = Cache(tmp_path).vectors("model1")
    a = store.encode(["x", "yy", "x"], fake_encoder(calls))
    b = store.encode(["yy", "zzz"], fake_encoder(calls))
    assert calls == [["x", "yy"], ["zzz"]]
    assert a.shape == (3, 4) and np.array_equal(a[0], a[2])
    assert np.array_equal(b[0], a[1])


def test_vector_store_persists_and_survives_zero_byte_keys(tmp_path):
    # a 16-byte key ending in 0x00 must round-trip (NumPy "S" dtypes would strip it)
    text = next(f"t{i}" for i in range(100_000) if text_key(f"t{i}").endswith(b"\x00"))
    calls = []
    Cache(tmp_path).vectors("m").encode([text, "other"], fake_encoder(calls))
    again = Cache(tmp_path).vectors("m")
    assert len(again) == 2
    again.encode([text, "other"], fake_encoder(calls))
    assert len(calls) == 1


def test_codecs_round_trip_without_pickle(tmp_path):
    cache = Cache(tmp_path)
    cache.get("results", "k1", lambda: {"q1": ["d1", "d2"]}, JSON)
    cache.get("arrays", "k2", lambda: {"v": np.arange(3)}, ARRAYS)
    fresh = Cache(tmp_path)
    assert fresh.get("results", "k1", lambda: None, JSON) == {"q1": ["d1", "d2"]}
    assert fresh.get("arrays", "k2", lambda: None, ARRAYS)["v"].tolist() == [0, 1, 2]
    assert fresh.builds["results"] == 0


def test_corrupt_entry_is_recomputed(tmp_path):
    cache = Cache(tmp_path)
    cache.get("results", "k", lambda: [1], JSON)
    (cache.root / "results" / "k.json").write_text("{not json", encoding="utf-8")
    assert Cache(tmp_path).get("results", "k", lambda: [2], JSON) == [2]


@pytest.mark.parametrize("key", ["../evil", "a/b", "C:x", "", "a" * 200, "UPPER"])
def test_keys_cannot_escape_the_cache_dir(tmp_path, key):
    with pytest.raises(ValueError):
        Cache(tmp_path).get("results", key, lambda: 1, JSON)


def test_store_without_disk_is_memory_only():
    store = VectorStore(None)
    out = store.encode([], fake_encoder([]))
    assert out.shape[0] == 0
