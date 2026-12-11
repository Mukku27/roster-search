"""Ranking contract for the checked-in directory and the hashing embedder.

A hit is acceptable when every profile in the top three is labeled relevant.
The ids live in data/labels.json so the metric report and this test judge
the same people.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roster.corpus import load_actor_documents
from roster.embeddings import HashingEmbedder
from roster.ranker import HybridRetriever


ROOT = Path(__file__).resolve().parents[1]


def _labeled_cases() -> list[tuple[str, set[str]]]:
    payload = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))
    return [(item["query"], set(item["relevant_ids"])) for item in payload["queries"]]


@pytest.fixture(scope="module")
def retriever(tmp_path_factory: pytest.TempPathFactory) -> HybridRetriever:
    actors = load_actor_documents(ROOT / "data" / "profiles.json")
    return HybridRetriever.build(
        actors,
        cache_dir=tmp_path_factory.mktemp("embeddings"),
        embedder=HashingEmbedder(),
    )


@pytest.mark.parametrize("query,relevant", _labeled_cases())
def test_top_three_profiles_satisfy_the_query(retriever: HybridRetriever, query: str, relevant: set[str]) -> None:
    results = retriever.search(query, top_k=3)
    found = [result.actor.actor_id for result in results]

    assert set(found) <= relevant
    assert results[0].evidence[0].startswith("dense:")
    assert results[0].evidence[1].startswith("lexical:")
