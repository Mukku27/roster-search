from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_loader import load_actor_documents, load_queries
from src.main import build_parser, run
from src.normalization import derive_actor_id
from src.openrouter import load_dotenv, parse_env_value
from src.query_parser import parse_query
from src.retriever import (
    DEFAULT_CANDIDATE_POOL_SIZE,
    HybridRetriever,
    cosine_similarity,
    location_matches,
    signal_boost,
    similarity_scores,
)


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


class RetrievalPrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.actors = load_actor_documents(ROOT / "random_actors.json")
        cls.retriever = HybridRetriever.build(
            cls.actors,
            cache_dir=ROOT / ".cache" / "test-embeddings",
            embedder=DeterministicEmbedder(),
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

    def test_query_parser_extracts_documented_signal_scope(self) -> None:
        parsed = parse_query("founders in sf who worked at Google for mentorship")

        self.assertIn("san francisco", parsed.locations)
        self.assertIn("google", parsed.companies)
        self.assertIn("founder", parsed.roles)
        self.assertIn("mentor", parsed.intents)
        self.assertIn("past_company", parsed.intents)

    def test_query_parser_preserves_unrecognized_terms_for_embeddings(self) -> None:
        parsed = parse_query("people building climate hardware communities")

        self.assertIn("climate hardware communities", parsed.expanded)
        self.assertFalse(parsed.locations)
        self.assertFalse(parsed.companies)

    def test_dotenv_loader_supports_common_value_formats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict("os.environ", {}, clear=True):
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "OPENROUTER_API_KEY='test-key'",
                        'OPENROUTER_EMBEDDING_MODEL="openai/text-embedding-3-small"',
                    ]
                ),
                encoding="utf-8",
            )
            load_dotenv(env_path)

            import os

            self.assertEqual(os.environ["OPENROUTER_API_KEY"], "test-key")
            self.assertEqual(os.environ["OPENROUTER_EMBEDDING_MODEL"], "openai/text-embedding-3-small")
            self.assertEqual(parse_env_value('"quoted"'), "quoted")

    def test_full_actor_representation_includes_structured_evidence_and_tags(self) -> None:
        actor = load_actor_documents(ROOT / "random_actors.json")[0]

        self.assertIn("David Thompson", actor.search_text)
        self.assertIn("University", actor.search_text)
        self.assertIn("fintech", actor.search_text.lower())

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

    def test_skill_intent_completeness_boost_prefers_full_constraint_matches(self) -> None:
        parsed = parse_query("someone who can mentor me for my startup for vison stuff")
        full_match = next(actor for actor in self.actors if actor.name == "Shivkumar Kalyanaraman")
        partial_match = next(actor for actor in self.actors if actor.name == "Omkar Kulkarni")

        self.assertGreater(signal_boost(parsed, full_match), signal_boost(parsed, partial_match))

    def test_similarity_uses_true_cosine(self) -> None:
        self.assertAlmostEqual(cosine_similarity([10.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        scores = similarity_scores([1.0, 0.0], [[10.0, 0.0], [1.0, 1.0]])
        self.assertGreater(scores[0], scores[1])

    def test_candidate_pool_size_defaults_to_best_experiment_setting(self) -> None:
        self.assertEqual(self.retriever.candidate_pool_size, DEFAULT_CANDIDATE_POOL_SIZE)
        self.assertEqual(DEFAULT_CANDIDATE_POOL_SIZE, 12)
        self.assertEqual(len(self.retriever.shortlist("Show me people who worked at Google")), 12)

    def test_top_k_is_guarded_by_candidate_pool_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds candidate_pool_size"):
            self.retriever.search("Show me people who worked at Google", top_k=13)

        with self.assertRaisesRegex(ValueError, "at least 1"):
            self.retriever.search("Show me people who worked at Google", top_k=0)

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
            debug_payload = json.loads(debug.read_text(encoding="utf-8"))

        self.assertEqual(len(payload), len(load_queries(ROOT / "queries.csv")))
        for item in payload:
            self.assertIn("query", item)
            self.assertIn("results", item)
            scores = [result["score"] for result in item["results"]]
            self.assertEqual(scores, sorted(scores, reverse=True))
            for result in item["results"]:
                self.assertIn("actor_id", result)
                self.assertIn("score", result)

        self.assertTrue(debug_payload)
        self.assertNotIn("retrieval_model", debug_payload[0])
        self.assertEqual(debug_payload[0]["candidate_pool_size"], 12)
        self.assertEqual(debug_payload[0]["similarity_metric"], "cosine")


if __name__ == "__main__":
    unittest.main()
