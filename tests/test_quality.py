"""Ranking contract for the checked-in directory and the hashing embedder.

A hit is acceptable when every profile in the top three satisfies the query.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from roster.corpus import load_actor_documents
from roster.embeddings import HashingEmbedder
from roster.ranker import HybridRetriever


ROOT = Path(__file__).resolve().parents[1]

RELEVANT = {
    "Find founders in San Francisco": {
        "directory:maya-kapoor",
        "directory:jonah-ellison",
        "directory:lena-ortiz",
    },
    "Show me people who worked at Google": {
        "directory:hannah-brooks",
        "directory:leo-martins",
        "directory:nina-choudhury",
        "directory:farah-qureshi",
    },
    "Marketing experts in fintech": {
        "directory:priya-shah",
        "directory:elena-vasquez",
        "directory:rebecca-stone",
        "directory:noah-klein",
    },
    "someone from blr good with ml": {
        "directory:meera-iyer",
        "directory:rohan-gupta",
        "directory:anika-bose",
        "directory:farah-qureshi",
        "directory:yuki-tanaka",
    },
    "someone who can mentor me for my startup for vison stuff": {
        "directory:helen-cho",
        "directory:victor-alvarez",
        "directory:paul-adler",
    },
    "fundraising advisors for a startup": {
        "directory:tom-becker",
        "directory:nora-feldman",
        "directory:ruth-keller",
    },
    "machine learning engineers in San Francisco": {
        "directory:felix-nguyen",
        "directory:caleb-ward",
        "directory:rita-alvarez",
    },
    "people who worked at Stripe": {
        "directory:priya-shah",
        "directory:samir-shah",
        "directory:jordan-hale",
    },
}


@pytest.fixture(scope="module")
def retriever(tmp_path_factory: pytest.TempPathFactory) -> HybridRetriever:
    actors = load_actor_documents(ROOT / "data" / "profiles.json")
    return HybridRetriever.build(
        actors,
        cache_dir=tmp_path_factory.mktemp("embeddings"),
        embedder=HashingEmbedder(),
    )


@pytest.mark.parametrize("query,relevant", RELEVANT.items())
def test_top_three_profiles_satisfy_the_query(retriever: HybridRetriever, query: str, relevant: set[str]) -> None:
    results = retriever.search(query, top_k=3)
    found = [result.actor.actor_id for result in results]

    assert set(found) <= relevant
    assert results[0].evidence[0].startswith("dense:")
    assert results[0].evidence[1].startswith("lexical:")
