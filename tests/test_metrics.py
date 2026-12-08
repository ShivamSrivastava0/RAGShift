import math

import pytest

from ragshift.metrics import hit_at_k, mrr_at_k, ndcg_at_k, parse_metric, recall_at_k, score


def test_ndcg_at_3_whiteboard_example():
    # Relevant documents at ranks 1 and 3: DCG = 1 + 1/log2(4) = 1.5, IDCG = 1 + 1/log2(3)
    ranked = ["a", "x", "b"]
    rels = {"a": 1, "b": 1}
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, rels, 3) == pytest.approx(expected)
    assert round(ndcg_at_k(ranked, rels, 3), 2) == 0.92


def test_ndcg_graded_and_perfect():
    rels = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], rels, 10) == pytest.approx(1.0)
    # swapped order: DCG = 1 + 2/log2(3); IDCG = 2 + 1/log2(3)
    swapped = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], rels, 10) == pytest.approx(swapped)
    assert ndcg_at_k(["x", "y"], rels, 10) == 0.0
    assert ndcg_at_k(["a"], {}, 10) == 0.0


def test_recall_hit_mrr():
    rels = {"a": 1, "b": 1, "c": 0}
    ranked = ["x", "b", "c", "a"]
    assert recall_at_k(ranked, rels, 2) == 0.5
    assert recall_at_k(ranked, rels, 4) == 1.0
    assert hit_at_k(ranked, rels, 1) == 0.0
    assert hit_at_k(ranked, rels, 2) == 1.0
    assert mrr_at_k(ranked, rels, 10) == 0.5
    assert mrr_at_k(ranked, rels, 1) == 0.0


def test_top_k_shorter_than_metric_depth():
    # top_k 5 evaluated with ndcg@10: missing ranks count as non-relevant
    rels = {"a": 1, "z": 1}
    assert ndcg_at_k(["a", "b", "c", "d", "e"], rels, 10) < 1.0


def test_parse_metric():
    assert parse_metric("nDCG@10") == ("ndcg", 10)
    assert score("hit@1", ["a"], {"a": 1}) == 1.0
    with pytest.raises(ValueError):
        parse_metric("precision@10")
