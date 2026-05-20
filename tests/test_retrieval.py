from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_loader import load_actor_documents, load_queries
from src.experiments import (
    actor_matches_label,
    compare_variant_rankings,
    parse_csv_values,
    parse_pool_sizes,
    score_candidate_pool,
)
from src.main import build_parser, run
from src.normalization import derive_actor_id
from src.openrouter import load_dotenv, parse_env_value
from src.query_parser import parse_query
from src.retriever import HybridRetriever, location_matches, signal_boost, similarity_scores


ROOT = Path(__file__).resolve().parents[1]


class DeterministicEmbedder:
    name = "deterministic-test-embedder"

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            buckets = [0.0] * 16
            for token in text.lower().split():
                index = sum(ord(ch) for ch in token) % len(buckets)
                buckets[index] += 1.0
            norm = math.sqrt(sum(value * value for value in buckets)) or 1.0
            vectors.append([value / norm for value in buckets])
        return vectors


class FakeOpenRouterClient:
    class Config:
        retrieval_model = "fake-retrieval-model"

    def __init__(self) -> None:
        self.config = self.Config()
        self.chat_completion_calls = 0

    def chat_completion(  # noqa: ANN001
        self,
        messages,
        model=None,
        temperature=0.0,
        max_tokens=500,
        response_format=None,
    ) -> str:
        self.chat_completion_calls += 1
        payload = json.loads(messages[-1]["content"])
        query = payload["query"].lower()
        candidates = payload["candidates"]

        def score(candidate: dict[str, object]) -> float:
            haystack = " ".join(
                str(candidate.get(field, "")).lower()
                for field in [
                    "name",
                    "headline",
                    "location",
                    "current_title",
                    "current_company",
                    "summary",
                ]
            )
            points = 0.0
            if "google" in query and "google" in haystack:
                points += 1.0
            if "san francisco" in query and any(term in haystack for term in ["san francisco", "sf", "bay area"]):
                points += 0.75
            if "fundraising" in query and "fundraising" in haystack:
                points += 0.5
            if "mentor" in query and "mentor" in haystack:
                points += 0.5
            return points

        ranked = sorted(candidates, key=score, reverse=True)
        results = []
        for index, candidate in enumerate(ranked[:5]):
            results.append(
                {
                    "actor_id": candidate["actor_id"],
                    "score": round(max(0.1, 1.0 - index * 0.1), 2),
                    "evidence": ["fake-reranker"],
                }
            )
        return json.dumps({"results": results})


class RetrievalPrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.actors = load_actor_documents(ROOT / "random_actors.json")
        cls.retriever = HybridRetriever.build(
            cls.actors,
            cache_dir=ROOT / ".cache" / "test-embeddings",
            embedder=DeterministicEmbedder(),
            client=FakeOpenRouterClient(),
            retrieval_model="fake-retrieval-model",
        )

    def test_actor_id_uses_primary_platform_identity(self) -> None:
        raw_actor = {
            "platform_identities": [
                {"platform": "linkedin", "platform_id": "primary-id", "is_primary": True},
            ],
            "profile": {"name": "Example Person"},
        }
        self.assertEqual(derive_actor_id(raw_actor), "linkedin:primary-id")

    def test_query_alias_expansion(self) -> None:
        parsed = parse_query("someone from blr good with ml and vison stuff")
        self.assertIn("bengaluru", parsed.locations)
        self.assertIn("machine learning", parsed.skills)
        self.assertIn("computer vision", parsed.skills)
        self.assertIn("bengaluru", parsed.expanded)
        self.assertIn("computer vision", parsed.expanded)

    def test_dotenv_loader_supports_common_value_formats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict("os.environ", {}, clear=True):
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "OPENROUTER_API_KEY='test-key'",
                        'OPENROUTER_RETRIEVAL_MODEL="openai/gpt-4o-mini"',
                    ]
                ),
                encoding="utf-8",
            )
            load_dotenv(env_path)

            import os

            self.assertEqual(os.environ["OPENROUTER_API_KEY"], "test-key")
            self.assertEqual(os.environ["OPENROUTER_RETRIEVAL_MODEL"], "openai/gpt-4o-mini")
            self.assertEqual(parse_env_value('"quoted"'), "quoted")

    def test_google_query_surfaces_google_alumni(self) -> None:
        results = self.retriever.search("Show me people who worked at Google", top_k=5)
        for result in results[:3]:
            companies = {company.lower() for company in result.actor.work_companies}
            self.assertTrue(any(company == "google" or company.startswith("google ") for company in companies))

    def test_san_francisco_and_bay_area_are_compatible(self) -> None:
        bay_area_actor = next(actor for actor in self.actors if actor.name == "Mike Patel")
        self.assertTrue(location_matches("san francisco", bay_area_actor))

    def test_exact_query_signals_boost_matching_actors(self) -> None:
        parsed = parse_query("Show me people who worked at Google")
        google_actor = next(actor for actor in self.actors if actor.name == "Emily Rodriguez")
        google_odc_actor = next(actor for actor in self.actors if actor.name == "Ishitva Goel")
        non_google_actor = next(actor for actor in self.actors if actor.name == "David Thompson")

        self.assertGreater(signal_boost(parsed, google_actor), signal_boost(parsed, non_google_actor))
        self.assertGreater(signal_boost(parsed, google_odc_actor), signal_boost(parsed, non_google_actor))

    def test_signal_boosts_can_be_disabled_for_experiments(self) -> None:
        boosted = HybridRetriever.build(
            self.actors,
            cache_dir=ROOT / ".cache" / "test-embeddings",
            embedder=DeterministicEmbedder(),
            client=FakeOpenRouterClient(),
            retrieval_model="fake-retrieval-model",
            use_signal_boosts=True,
        )
        unboosted = HybridRetriever.build(
            self.actors,
            cache_dir=ROOT / ".cache" / "test-embeddings",
            embedder=DeterministicEmbedder(),
            client=FakeOpenRouterClient(),
            retrieval_model="fake-retrieval-model",
            use_signal_boosts=False,
        )

        self.assertTrue(boosted.use_signal_boosts)
        self.assertFalse(unboosted.use_signal_boosts)

    def test_reranker_can_be_disabled_for_experiments(self) -> None:
        client = FakeOpenRouterClient()
        retriever = HybridRetriever.build(
            self.actors,
            cache_dir=ROOT / ".cache" / "test-embeddings",
            embedder=DeterministicEmbedder(),
            client=client,
            retrieval_model="fake-retrieval-model",
            use_reranker=False,
        )

        results = retriever.search("Show me people who worked at Google", top_k=5)

        self.assertFalse(retriever.use_reranker)
        self.assertEqual(client.chat_completion_calls, 0)
        self.assertTrue(results)
        self.assertTrue(all(result.retrieval_score == 0.0 for result in results))

    def test_similarity_metric_can_be_switched_for_experiments(self) -> None:
        cosine = similarity_scores([1.0, 0.0], [[10.0, 0.0], [1.0, 1.0]], "cosine")
        dot_product = similarity_scores([1.0, 0.0], [[10.0, 0.0], [1.0, 1.0]], "dot_product")

        self.assertGreater(cosine[1], 0.8)
        self.assertGreater(dot_product[0], dot_product[1])

    def test_candidate_pool_size_controls_shortlist_length(self) -> None:
        retriever = HybridRetriever.build(
            self.actors,
            cache_dir=ROOT / ".cache" / "test-embeddings",
            embedder=DeterministicEmbedder(),
            client=FakeOpenRouterClient(),
            retrieval_model="fake-retrieval-model",
            candidate_pool_size=8,
        )

        self.assertEqual(len(retriever.shortlist("Show me people who worked at Google")), 8)

    def test_candidate_pool_scoring_counts_relevant_candidates(self) -> None:
        candidates = self.retriever.shortlist("Show me people who worked at Google")
        score = score_candidate_pool("Show me people who worked at Google", self.actors, candidates)

        self.assertGreater(score["total_relevant_actors"], 0)
        self.assertGreater(score["relevant_candidates_in_pool"], 0)
        self.assertGreater(score["candidate_pool_recall"], 0.0)

    def test_pool_size_parser_uses_positive_integer_values(self) -> None:
        self.assertEqual(parse_pool_sizes("8, 12,20"), [8, 12, 20])
        with self.assertRaises(ValueError):
            parse_pool_sizes("8,0")

    def test_csv_value_parser_strips_empty_items(self) -> None:
        self.assertEqual(parse_csv_values("model/a, model/b,, model/c "), ["model/a", "model/b", "model/c"])

    def test_ranking_change_comparison_reports_query_differences(self) -> None:
        changes = compare_variant_rankings(
            [
                {"name": "dot_product", "queries": [{"query": "q", "results": [{"actor_id": "a"}]}]},
                {"name": "cosine", "queries": [{"query": "q", "results": [{"actor_id": "b"}]}]},
            ]
        )

        self.assertEqual(changes[0]["query"], "q")

    def test_actor_search_representation_can_be_profile_only_or_full(self) -> None:
        profile_actor = load_actor_documents(ROOT / "random_actors.json", representation="profile")[0]
        full_actor = load_actor_documents(ROOT / "random_actors.json", representation="full")[0]

        self.assertIn("David Thompson", profile_actor.search_text)
        self.assertNotIn("University", profile_actor.search_text)
        self.assertIn("University", full_actor.search_text)
        self.assertIn("fintech", full_actor.search_text.lower())

    def test_experiment_google_label_matches_work_title_context(self) -> None:
        actor = next(actor for actor in self.actors if actor.name == "Ishitva Goel")

        self.assertTrue(actor_matches_label(actor, "google"))

    def test_end_to_end_output_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results.json"
            debug = Path(temp_dir) / "debug.json"
            args = build_parser().parse_args(
                [
                    "--actors",
                    str(ROOT / "random_actors.json"),
                    "--queries",
                    str(ROOT / "queries.csv"),
                    "--output",
                    str(output),
                    "--debug-output",
                    str(debug),
                    "--top-k",
                    "5",
                ]
            )
            with patch("src.main.HybridRetriever.build", return_value=self.retriever):
                run(args)
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(len(payload), len(load_queries(ROOT / "queries.csv")))
        for item in payload:
            self.assertIn("query", item)
            self.assertIn("results", item)
            scores = [result["score"] for result in item["results"]]
            self.assertEqual(scores, sorted(scores, reverse=True))
            for result in item["results"]:
                self.assertIn("actor_id", result)
                self.assertIn("score", result)


if __name__ == "__main__":
    unittest.main()
