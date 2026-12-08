"""Guards on untrusted input: dataset names, downloaded archives, config files."""

import io
import zipfile

import pytest

from ragshift import ConfigError, parse_config
from ragshift import data as data_mod


def zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def fake_urlopen(payload: bytes):
    def urlopen(url, context=None, timeout=None):
        assert url.startswith("https://") and context is not None and timeout
        return io.BytesIO(payload)

    return urlopen


@pytest.mark.parametrize("name", ["../etc", "a/b", "Scifact", "", "x" * 80, "sci fact"])
def test_bad_beir_names_are_rejected(name, tmp_path):
    with pytest.raises(ValueError):
        data_mod.download_beir(name, tmp_path)
    with pytest.raises(ConfigError):
        parse_config(
            {"dataset": {"kind": "beir", "name": name}, "baseline": {"embedder": {"model": "h"}}}
        )


def test_zip_slip_is_refused(tmp_path, monkeypatch):
    evil = zip_bytes({"../../outside.txt": b"x", "demo/corpus.jsonl": b"{}"})
    monkeypatch.setattr(data_mod.urllib.request, "urlopen", fake_urlopen(evil))
    with pytest.raises(ValueError, match="unsafe path"):
        data_mod.download_beir("demo", tmp_path / "data")
    assert not (tmp_path / "outside.txt").exists()


def test_download_and_unpacked_sizes_are_capped(tmp_path, monkeypatch):
    big = zip_bytes({"demo/corpus.jsonl": b"0" * 5000})
    monkeypatch.setattr(data_mod.urllib.request, "urlopen", fake_urlopen(big))
    monkeypatch.setattr(data_mod, "MAX_UNPACKED_BYTES", 1000)
    with pytest.raises(ValueError, match="safety limit"):
        data_mod.download_beir("demo", tmp_path)
    monkeypatch.setattr(data_mod, "MAX_DOWNLOAD_BYTES", 10)
    with pytest.raises(ValueError, match="larger than"):
        data_mod.download_beir("demo", tmp_path)


def test_good_archive_unpacks(tmp_path, monkeypatch):
    ok = zip_bytes({"demo/corpus.jsonl": b'{"_id": "d1", "text": "hi"}\n'})
    monkeypatch.setattr(data_mod.urllib.request, "urlopen", fake_urlopen(ok))
    assert (data_mod.download_beir("demo", tmp_path) / "corpus.jsonl").exists()


def test_yaml_tags_cannot_construct_objects(tmp_path):
    from ragshift import load_config

    bad = tmp_path / "evil.yaml"
    bad.write_text("baseline: !!python/object/apply:os.system ['echo pwned']\n")
    with pytest.raises(ConfigError):
        load_config(bad)
