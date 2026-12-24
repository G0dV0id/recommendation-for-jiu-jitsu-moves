"""
Unit tests for similarity.py.

Run with: pytest tests/test_similarity.py -v
(run from the project root, with src/ on the path — see conftest.py)

The u001/u005 benchmark values here (0.935 cosine, -0.265 pearson) were
hand-computed earlier — see the chat history / README for the worked
example. These are the ground truth: if your code doesn't match these,
the code is wrong, not the benchmark.
"""

import math
import pytest 
from similarity import cosine_similarity, pearson_correlation


def test_cosine_identical_vectors():
    a = {"i001": 5, "i002": 3}
    b = {"i001": 5, "i002": 3}
    assert cosine_similarity(a, b) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors():
    a = {"i001": 1, "i002": 0}
    b = {"i001": 0, "i002": 1}
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_no_overlap_returns_zero():
    a = {"i001": 5}
    b = {"i002": 3}
    assert cosine_similarity(a, b) == 0.0


def test_cosine_empty_vectors_returns_zero():
    assert cosine_similarity({}, {}) == 0.0


def test_cosine_hand_computed_u001_u005():
    u001 = {"i001": 5, "i002": 3, "i007": 4, "i016": 5, "i017": 4,
            "i024": 4, "i003": 2, "i019": 2}
    u005 = {"i001": 4, "i002": 4, "i003": 4, "i007": 3, "i009": 3,
            "i016": 3, "i024": 5, "i015": 3}
    assert cosine_similarity(u001, u005) == pytest.approx(0.935, abs=0.001)


def test_pearson_hand_computed_u001_u005():
    u001 = {"i001": 5, "i002": 3, "i007": 4, "i016": 5, "i017": 4,
            "i024": 4, "i003": 2, "i019": 2}
    u005 = {"i001": 4, "i002": 4, "i003": 4, "i007": 3, "i009": 3,
            "i016": 3, "i024": 5, "i015": 3}
    assert pearson_correlation(u001, u005) == pytest.approx(-0.265, abs=0.005)


def test_pearson_no_overlap_returns_zero():
    a = {"i001": 5}
    b = {"i002": 3}
    assert pearson_correlation(a, b) == 0.0


def test_pearson_identical_vectors_high_correlation():
    # Identical vectors should correlate perfectly, EXCEPT if they're
    # constant (all same value) — then variance is 0 and correlation
    # is mathematically undefined. Use a non-constant example.
    a = {"i001": 5, "i002": 1, "i003": 3}
    b = {"i001": 5, "i002": 1, "i003": 3}
    assert pearson_correlation(a, b) == pytest.approx(1.0, abs=0.01)