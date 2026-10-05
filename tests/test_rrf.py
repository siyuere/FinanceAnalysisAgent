"""Tests for Reciprocal Rank Fusion used by the pgvector retrieval backend."""

from agent.retrieval.hybrid_search import rrf_fuse


def test_doc_in_both_lists_beats_doc_in_one():
    fused = rrf_fuse([[1, 2, 3], [3, 4]], k=60)
    ids = [doc_id for doc_id, _ in fused]
    # 3 is ranked by both legs, so it outranks 1 (top of only one leg).
    assert ids[0] == 3
    assert set(ids) == {1, 2, 3, 4}


def test_scores_follow_formula():
    fused = dict(rrf_fuse([[10], [20, 10]], k=60))
    assert fused[10] == 1 / 61 + 1 / 62
    assert fused[20] == 1 / 61


def test_empty_lists():
    assert rrf_fuse([[], []]) == []
