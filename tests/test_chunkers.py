from ragshift.config import ChunkerConfig
from ragshift.pipeline.chunkers import chunk_corpus, fixed_chunks, sentence_chunks


def words(n, start=0):
    return " ".join(f"w{i}" for i in range(start, start + n))


def test_fixed_chunks_overlap_and_coverage():
    chunks = fixed_chunks(words(10), size=4, overlap=1)
    assert [len(c) for c in chunks] == [4, 4, 4]
    assert chunks[0][-1] == chunks[1][0]  # one token of overlap
    assert chunks[-1][-1] == "w9"  # nothing lost at the end
    assert fixed_chunks("", 4, 0) == []


def test_sentence_chunks_keep_sentences_whole():
    text = "Aa bb cc. Dd ee ff. Gg hh ii."
    chunks = sentence_chunks(text, size=6, overlap=0)
    assert [" ".join(c) for c in chunks] == ["Aa bb cc. Dd ee ff.", "Gg hh ii."]


def test_sentence_chunks_overlap_carries_last_sentence():
    text = "Aa bb cc. Dd ee ff. Gg hh ii."
    chunks = sentence_chunks(text, size=6, overlap=3)
    assert [" ".join(c) for c in chunks] == ["Aa bb cc. Dd ee ff.", "Dd ee ff. Gg hh ii."]


def test_long_sentence_is_split():
    chunks = sentence_chunks(words(25) + ".", size=10, overlap=0)
    assert all(len(c) <= 10 for c in chunks)
    assert sum(len(c) for c in chunks) == 25


def test_chunk_corpus_map_and_shuffle():
    corpus = {"d1": words(20), "d2": "", "d3": words(3)}
    cs = chunk_corpus(corpus, ChunkerConfig(strategy="fixed", size=8, overlap=0))
    assert cs.doc_ids == ["d1", "d3"]  # empty document dropped
    assert list(cs.owner) == [0, 0, 0, 1]
    assert list(cs.starts) == [0, 3]
    shuffled = chunk_corpus(corpus, ChunkerConfig(strategy="fixed", size=8, shuffle_seed=1))
    assert sorted(shuffled.doc_ids) == ["d1", "d3"]
