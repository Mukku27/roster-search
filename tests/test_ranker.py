from __future__ import annotations

import pytest

from roster.embeddings import HashingEmbedder
from roster.ranker import HybridRetriever, cosine_similarity, dense_similarity


def test_cosine_is_scale_invariant() -> None:
    assert cosine_similarity([10.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert dense_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert dense_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(0.0)


def test_mismatched_or_non_finite_vectors_score_zero() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0]) == 0.0
    assert cosine_similarity([1.0], [float("nan")]) == 0.0


def test_top_k_must_be_positive(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from roster.documents import build_actor_document

    actor = build_actor_document(
        {
            "platform_identities": [{"platform": "directory", "platform_id": "ada", "is_primary": True}],
            "profile": {"name": "Ada Example", "headline": "Engineer", "location": "Lisbon, Portugal"},
        }
    )
    retriever = HybridRetriever.build([actor], cache_dir=tmp_path, embedder=HashingEmbedder(dimensions=32))

    with pytest.raises(ValueError, match="at least 1"):
        retriever.search("engineer", top_k=0)


def test_search_returns_the_whole_directory_when_top_k_exceeds_it(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from roster.documents import build_actor_document

    actors = [
        build_actor_document(
            {
                "platform_identities": [{"platform": "directory", "platform_id": slug, "is_primary": True}],
                "profile": {"name": name, "headline": headline, "location": "Lisbon, Portugal"},
            }
        )
        for slug, name, headline in (
            ("ada", "Ada Example", "Education researcher"),
            ("bea", "Bea Example", "Hardware engineer"),
        )
    ]
    retriever = HybridRetriever.build(actors, cache_dir=tmp_path, embedder=HashingEmbedder(dimensions=32))

    results = retriever.search("education researcher", top_k=10)

    assert len(results) == 2
    assert results[0].score >= results[1].score
    assert results[0].evidence[0].startswith("dense:")
