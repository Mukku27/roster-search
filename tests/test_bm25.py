from __future__ import annotations

import math

import pytest

from roster.bm25 import BM25Index, normalize_scores


def test_repeated_query_term_outranks_a_single_mention() -> None:
    index = BM25Index(
        [
            ["google", "google", "search", "infrastructure"],
            ["google", "maps"],
            ["cooking", "recipes"],
        ]
    )

    scores = index.scores(["google"])

    assert scores[0] > scores[1] > scores[2]
    assert scores[2] == 0.0


def test_unknown_and_empty_queries_score_zero() -> None:
    index = BM25Index([["ledger", "payments"], ["design", "systems"]])

    assert index.scores(["not-in-the-index"]) == [0.0, 0.0]
    assert index.scores([]) == [0.0, 0.0]


def test_empty_corpus_returns_no_scores() -> None:
    index = BM25Index([])

    assert index.scores(["google"]) == []
    assert index.idf("google") == pytest.approx(math.log(2.0))


def test_duplicate_query_tokens_are_not_counted_twice() -> None:
    index = BM25Index([["google", "search"]])

    assert index.scores(["google", "google"]) == index.scores(["google"])


def test_normalize_scores_spreads_the_observed_range() -> None:
    assert normalize_scores([2.0, 4.0, 3.0]) == [0.0, 1.0, 0.5]
    assert normalize_scores([0.0, 0.0]) == [0.0, 0.0]
    assert normalize_scores([1.5, 1.5]) == [1.0, 1.0]
    assert normalize_scores([]) == []


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        BM25Index([["google"]], k1=-0.1)
    with pytest.raises(ValueError):
        BM25Index([["google"]], b=1.2)
