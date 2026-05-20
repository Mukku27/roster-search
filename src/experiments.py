from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .data_loader import load_actor_documents, load_queries
from .embeddings import OpenRouterEmbedder
from .models import ActorDocument, RankedResult
from .normalization import SearchRepresentation
from .openrouter import OpenRouterError
from .retriever import (
    HybridRetriever,
    RetrievalCandidate,
    SimilarityMetric,
    company_matches,
    company_mentioned_in_work_context,
    location_matches,
)
from .text_utils import normalize_text


REPRESENTATIONS: tuple[SearchRepresentation, ...] = ("profile", "full")
SIGNAL_BOOST_VARIANTS = (
    ("boosts_off", False),
    ("boosts_on", True),
)
RERANKER_VARIANTS = (
    ("embedding_only", False),
    ("llm_reranked", True),
)
DEFAULT_POOL_SIZES = (8, 12, 20, 50)
DEFAULT_EMBEDDING_MODELS = (
    "openai/text-embedding-3-small",
    "google/gemini-embedding-2-preview",
    "perplexity/pplx-embed-v1-0.6b",
    "qwen/qwen3-embedding-4b",
)
SIMILARITY_VARIANTS: tuple[SimilarityMetric, ...] = ("dot_product", "cosine")

EXPECTED_LABELS = {
    "Find founders in San Francisco": ("founder", "san_francisco"),
    "Show me people who worked at Google": ("google",),
    "Marketing experts in fintech": ("marketing", "fintech"),
    "someone from blr good with ml": ("bengaluru", "machine_learning"),
    "someone who can mentor me for my startup for vison stuff": ("mentor", "startup", "computer_vision"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run retrieval quality experiments.")
    subparsers = parser.add_subparsers(dest="experiment", required=True)

    representation = subparsers.add_parser(
        "representation-ablation",
        help="Compare profile-only embeddings against full actor-document embeddings.",
    )
    representation.add_argument("--actors", default="random_actors.json", help="Path to actor JSON input.")
    representation.add_argument("--queries", default="queries.csv", help="Path to query CSV input.")
    representation.add_argument(
        "--output",
        default="outputs/experiments/representation_ablation.json",
        help="Path for experiment JSON output.",
    )
    representation.add_argument("--top-k", type=int, default=5, help="Number of actors to retrieve per query.")
    representation.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    representation.add_argument(
        "--candidate-pool-size",
        type=int,
        default=12,
        help="Number of embedding candidates to pass to the reranker.",
    )

    boosts = subparsers.add_parser(
        "exact-signal-boosts",
        help="Compare retrieval with exact-match shortlist boosts disabled and enabled.",
    )
    boosts.add_argument("--actors", default="random_actors.json", help="Path to actor JSON input.")
    boosts.add_argument("--queries", default="queries.csv", help="Path to query CSV input.")
    boosts.add_argument(
        "--output",
        default="outputs/experiments/exact_signal_boosts.json",
        help="Path for experiment JSON output.",
    )
    boosts.add_argument("--top-k", type=int, default=5, help="Number of actors to retrieve per query.")
    boosts.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    boosts.add_argument(
        "--candidate-pool-size",
        type=int,
        default=12,
        help="Number of embedding candidates to pass to the reranker.",
    )
    boosts.add_argument(
        "--representation",
        choices=["profile", "full"],
        default="full",
        help="Actor text representation used for embeddings.",
    )

    pools = subparsers.add_parser(
        "candidate-pool-size",
        help="Compare candidate pool sizes before reranking.",
    )
    pools.add_argument("--actors", default="random_actors.json", help="Path to actor JSON input.")
    pools.add_argument("--queries", default="queries.csv", help="Path to query CSV input.")
    pools.add_argument(
        "--output",
        default="outputs/experiments/candidate_pool_size.json",
        help="Path for experiment JSON output.",
    )
    pools.add_argument("--top-k", type=int, default=5, help="Number of actors to retrieve per query.")
    pools.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    pools.add_argument(
        "--pool-sizes",
        default="8,12,20,50",
        help="Comma-separated candidate pool sizes to evaluate.",
    )
    pools.add_argument(
        "--representation",
        choices=["profile", "full"],
        default="full",
        help="Actor text representation used for embeddings.",
    )
    pools.add_argument(
        "--disable-signal-boosts",
        action="store_true",
        help="Disable deterministic exact-match boosts during candidate shortlisting.",
    )

    reranker = subparsers.add_parser(
        "reranker-on-off",
        help="Compare deterministic embedding shortlist ranking against LLM reranking.",
    )
    reranker.add_argument("--actors", default="random_actors.json", help="Path to actor JSON input.")
    reranker.add_argument("--queries", default="queries.csv", help="Path to query CSV input.")
    reranker.add_argument(
        "--output",
        default="outputs/experiments/reranker_on_off.json",
        help="Path for experiment JSON output.",
    )
    reranker.add_argument("--top-k", type=int, default=5, help="Number of actors to retrieve per query.")
    reranker.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    reranker.add_argument(
        "--candidate-pool-size",
        type=int,
        default=12,
        help="Number of embedding candidates to use before final ranking.",
    )
    reranker.add_argument(
        "--representation",
        choices=["profile", "full"],
        default="full",
        help="Actor text representation used for embeddings.",
    )
    reranker.add_argument(
        "--disable-signal-boosts",
        action="store_true",
        help="Disable deterministic exact-match boosts during candidate shortlisting.",
    )

    embeddings = subparsers.add_parser(
        "embedding-model",
        help="Compare OpenRouter embedding models with the current retrieval settings.",
    )
    embeddings.add_argument("--actors", default="random_actors.json", help="Path to actor JSON input.")
    embeddings.add_argument("--queries", default="queries.csv", help="Path to query CSV input.")
    embeddings.add_argument(
        "--output",
        default="outputs/experiments/embedding_model.json",
        help="Path for experiment JSON output.",
    )
    embeddings.add_argument("--top-k", type=int, default=5, help="Number of actors to retrieve per query.")
    embeddings.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    embeddings.add_argument(
        "--candidate-pool-size",
        type=int,
        default=12,
        help="Number of embedding candidates to use before final ranking.",
    )
    embeddings.add_argument(
        "--models",
        default=",".join(DEFAULT_EMBEDDING_MODELS),
        help="Comma-separated OpenRouter embedding model names to evaluate.",
    )
    embeddings.add_argument(
        "--representation",
        choices=["profile", "full"],
        default="full",
        help="Actor text representation used for embeddings.",
    )
    embeddings.add_argument(
        "--enable-reranker",
        action="store_true",
        help="Enable chat reranking. Disabled by default so the embedding model is isolated.",
    )
    embeddings.add_argument(
        "--disable-signal-boosts",
        action="store_true",
        help="Disable deterministic exact-match boosts during candidate shortlisting.",
    )

    similarity = subparsers.add_parser(
        "true-cosine-vs-dot-product",
        help="Compare unnormalized dot-product ranking against true cosine ranking.",
    )
    similarity.add_argument("--actors", default="random_actors.json", help="Path to actor JSON input.")
    similarity.add_argument("--queries", default="queries.csv", help="Path to query CSV input.")
    similarity.add_argument(
        "--output",
        default="outputs/experiments/true_cosine_vs_dot_product.json",
        help="Path for experiment JSON output.",
    )
    similarity.add_argument("--top-k", type=int, default=5, help="Number of actors to retrieve per query.")
    similarity.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    similarity.add_argument(
        "--candidate-pool-size",
        type=int,
        default=12,
        help="Number of embedding candidates to use before final ranking.",
    )
    similarity.add_argument(
        "--representation",
        choices=["profile", "full"],
        default="full",
        help="Actor text representation used for embeddings.",
    )
    similarity.add_argument(
        "--enable-reranker",
        action="store_true",
        help="Enable chat reranking. Disabled by default so similarity math is isolated.",
    )
    similarity.add_argument(
        "--disable-signal-boosts",
        action="store_true",
        help="Disable deterministic exact-match boosts during candidate shortlisting.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    if args.experiment == "representation-ablation":
        run_representation_ablation(args)
        return
    if args.experiment == "exact-signal-boosts":
        run_exact_signal_boosts(args)
        return
    if args.experiment == "candidate-pool-size":
        run_candidate_pool_size(args)
        return
    if args.experiment == "reranker-on-off":
        run_reranker_on_off(args)
        return
    if args.experiment == "embedding-model":
        run_embedding_model(args)
        return
    if args.experiment == "true-cosine-vs-dot-product":
        run_true_cosine_vs_dot_product(args)
        return
    raise ValueError(f"Unknown experiment: {args.experiment}")


def run_representation_ablation(args: argparse.Namespace) -> None:
    queries = load_queries(args.queries)
    payload = {
        "experiment": "representation-ablation",
        "metric": "top3_relevance",
        "top_k": args.top_k,
        "candidate_pool_size": args.candidate_pool_size,
        "representations": [],
    }

    for representation in REPRESENTATIONS:
        started = time.perf_counter()
        actors = load_actor_documents(args.actors, representation=representation)
        retriever = HybridRetriever.build(
            actors,
            cache_dir=args.cache_dir,
            candidate_pool_size=args.candidate_pool_size,
        )
        query_rows = []
        top3_scores: list[float] = []
        queries_with_relevant_top3 = 0

        for query in queries:
            results = retriever.search(query, top_k=args.top_k)
            row = score_query(query, results)
            query_rows.append(row)
            top3_scores.append(row["top3_relevance"])
            if row["relevant_in_top3"]:
                queries_with_relevant_top3 += 1

        runtime = time.perf_counter() - started
        payload["representations"].append(
            {
                "name": representation,
                "embedder": retriever.embedder.name,
                "retrieval_model": retriever.retrieval_model,
                "top3_relevance": round(sum(top3_scores) / len(top3_scores), 4) if top3_scores else 0.0,
                "queries_with_relevant_top3": queries_with_relevant_top3,
                "query_count": len(queries),
                "average_runtime_seconds": round(runtime / len(queries), 4) if queries else round(runtime, 4),
                "queries": query_rows,
            }
        )

    write_json(args.output, payload)
    print_summary(payload)


def run_true_cosine_vs_dot_product(args: argparse.Namespace) -> None:
    actors = load_actor_documents(args.actors, representation=args.representation)
    queries = load_queries(args.queries)
    payload = {
        "experiment": "true-cosine-vs-dot-product",
        "metric": "top3_relevance",
        "top_k": args.top_k,
        "candidate_pool_size": args.candidate_pool_size,
        "representation": args.representation,
        "signal_boosts_enabled": not args.disable_signal_boosts,
        "reranker_enabled": args.enable_reranker,
        "variants": [],
    }

    for metric in SIMILARITY_VARIANTS:
        started = time.perf_counter()
        retriever = HybridRetriever.build(
            actors,
            cache_dir=args.cache_dir,
            candidate_pool_size=args.candidate_pool_size,
            use_signal_boosts=not args.disable_signal_boosts,
            use_reranker=args.enable_reranker,
            similarity_metric=metric,
        )
        query_rows = []
        relevance_scores: list[float] = []
        constraint_hit_rates: list[float] = []
        queries_with_relevant_top3 = 0

        for query in queries:
            results = retriever.search(query, top_k=args.top_k)
            row = score_query(query, results)
            query_rows.append(row)
            relevance_scores.append(row["top3_relevance"])
            constraint_hit_rates.append(row["top3_constraint_hit_rate"])
            if row["relevant_in_top3"]:
                queries_with_relevant_top3 += 1

        runtime = time.perf_counter() - started
        payload["variants"].append(
            {
                "name": metric,
                "similarity_metric": metric,
                "embedder": retriever.embedder.name,
                "top3_relevance": round(sum(relevance_scores) / len(relevance_scores), 4)
                if relevance_scores
                else 0.0,
                "top3_constraint_hit_rate": round(sum(constraint_hit_rates) / len(constraint_hit_rates), 4)
                if constraint_hit_rates
                else 0.0,
                "queries_with_relevant_top3": queries_with_relevant_top3,
                "query_count": len(queries),
                "average_runtime_seconds": round(runtime / len(queries), 4) if queries else round(runtime, 4),
                "queries": query_rows,
            }
        )

    payload["ranking_changes"] = compare_variant_rankings(payload["variants"])
    write_json(args.output, payload)
    print_summary(payload)


def run_embedding_model(args: argparse.Namespace) -> None:
    actors = load_actor_documents(args.actors, representation=args.representation)
    queries = load_queries(args.queries)
    model_names = parse_csv_values(args.models)
    payload = {
        "experiment": "embedding-model",
        "metric": "top3_relevance",
        "top_k": args.top_k,
        "candidate_pool_size": args.candidate_pool_size,
        "representation": args.representation,
        "signal_boosts_enabled": not args.disable_signal_boosts,
        "reranker_enabled": args.enable_reranker,
        "variants": [],
    }

    for model_name in model_names:
        started = time.perf_counter()
        query_rows = []
        relevance_scores: list[float] = []
        constraint_hit_rates: list[float] = []
        queries_with_relevant_top3 = 0

        try:
            retriever = HybridRetriever.build(
                actors,
                cache_dir=args.cache_dir,
                embedder=OpenRouterEmbedder(model_name=model_name),
                candidate_pool_size=args.candidate_pool_size,
                use_signal_boosts=not args.disable_signal_boosts,
                use_reranker=args.enable_reranker,
            )

            for query in queries:
                results = retriever.search(query, top_k=args.top_k)
                row = score_query(query, results)
                query_rows.append(row)
                relevance_scores.append(row["top3_relevance"])
                constraint_hit_rates.append(row["top3_constraint_hit_rate"])
                if row["relevant_in_top3"]:
                    queries_with_relevant_top3 += 1

            runtime = time.perf_counter() - started
            payload["variants"].append(
                {
                    "name": model_name,
                    "status": "ok",
                    "embedder": retriever.embedder.name,
                    "top3_relevance": round(sum(relevance_scores) / len(relevance_scores), 4)
                    if relevance_scores
                    else 0.0,
                    "top3_constraint_hit_rate": round(sum(constraint_hit_rates) / len(constraint_hit_rates), 4)
                    if constraint_hit_rates
                    else 0.0,
                    "queries_with_relevant_top3": queries_with_relevant_top3,
                    "query_count": len(queries),
                    "average_runtime_seconds": round(runtime / len(queries), 4) if queries else round(runtime, 4),
                    "setup_friction": "none",
                    "queries": query_rows,
                }
            )
        except Exception as exc:  # noqa: BLE001 - experiment output should capture provider/model failures.
            runtime = time.perf_counter() - started
            payload["variants"].append(
                {
                    "name": model_name,
                    "status": "error",
                    "embedder": model_name,
                    "top3_relevance": 0.0,
                    "top3_constraint_hit_rate": 0.0,
                    "queries_with_relevant_top3": 0,
                    "query_count": len(queries),
                    "average_runtime_seconds": round(runtime / len(queries), 4) if queries else round(runtime, 4),
                    "setup_friction": str(exc),
                    "queries": query_rows,
                }
            )

    write_json(args.output, payload)
    print_summary(payload)


def run_reranker_on_off(args: argparse.Namespace) -> None:
    actors = load_actor_documents(args.actors, representation=args.representation)
    queries = load_queries(args.queries)
    payload = {
        "experiment": "reranker-on-off",
        "metric": "top3_relevance",
        "top_k": args.top_k,
        "candidate_pool_size": args.candidate_pool_size,
        "representation": args.representation,
        "signal_boosts_enabled": not args.disable_signal_boosts,
        "variants": [],
    }

    for variant_name, use_reranker in RERANKER_VARIANTS:
        started = time.perf_counter()
        retriever = HybridRetriever.build(
            actors,
            cache_dir=args.cache_dir,
            candidate_pool_size=args.candidate_pool_size,
            use_signal_boosts=not args.disable_signal_boosts,
            use_reranker=use_reranker,
        )
        query_rows = []
        relevance_scores: list[float] = []
        constraint_hit_rates: list[float] = []
        queries_with_relevant_top3 = 0

        for query in queries:
            results = retriever.search(query, top_k=args.top_k)
            row = score_query(query, results)
            query_rows.append(row)
            relevance_scores.append(row["top3_relevance"])
            constraint_hit_rates.append(row["top3_constraint_hit_rate"])
            if row["relevant_in_top3"]:
                queries_with_relevant_top3 += 1

        runtime = time.perf_counter() - started
        payload["variants"].append(
            {
                "name": variant_name,
                "reranker_enabled": use_reranker,
                "estimated_reranker_calls": len(queries) if use_reranker else 0,
                "embedder": retriever.embedder.name,
                "retrieval_model": retriever.retrieval_model if use_reranker else None,
                "top3_relevance": round(sum(relevance_scores) / len(relevance_scores), 4)
                if relevance_scores
                else 0.0,
                "top3_constraint_hit_rate": round(sum(constraint_hit_rates) / len(constraint_hit_rates), 4)
                if constraint_hit_rates
                else 0.0,
                "queries_with_relevant_top3": queries_with_relevant_top3,
                "query_count": len(queries),
                "average_runtime_seconds": round(runtime / len(queries), 4) if queries else round(runtime, 4),
                "queries": query_rows,
            }
        )

    write_json(args.output, payload)
    print_summary(payload)


def run_candidate_pool_size(args: argparse.Namespace) -> None:
    actors = load_actor_documents(args.actors, representation=args.representation)
    queries = load_queries(args.queries)
    pool_sizes = parse_pool_sizes(args.pool_sizes)
    payload = {
        "experiment": "candidate-pool-size",
        "metric": "candidate_pool_recall",
        "top_k": args.top_k,
        "pool_sizes": pool_sizes,
        "representation": args.representation,
        "signal_boosts_enabled": not args.disable_signal_boosts,
        "variants": [],
    }

    for pool_size in pool_sizes:
        started = time.perf_counter()
        retriever = HybridRetriever.build(
            actors,
            cache_dir=args.cache_dir,
            candidate_pool_size=pool_size,
            use_signal_boosts=not args.disable_signal_boosts,
        )
        query_rows = []
        relevance_scores: list[float] = []
        constraint_hit_rates: list[float] = []
        pool_recalls: list[float] = []
        queries_with_relevant_top3 = 0

        for query in queries:
            candidates = retriever.shortlist(query)
            results = retriever.search(query, top_k=args.top_k)
            row = score_query(query, results)
            row.update(score_candidate_pool(query, actors, candidates))
            query_rows.append(row)
            relevance_scores.append(row["top3_relevance"])
            constraint_hit_rates.append(row["top3_constraint_hit_rate"])
            pool_recalls.append(row["candidate_pool_recall"])
            if row["relevant_in_top3"]:
                queries_with_relevant_top3 += 1

        runtime = time.perf_counter() - started
        payload["variants"].append(
            {
                "name": f"pool_{pool_size}",
                "candidate_pool_size": pool_size,
                "embedder": retriever.embedder.name,
                "retrieval_model": retriever.retrieval_model,
                "candidate_pool_recall": round(sum(pool_recalls) / len(pool_recalls), 4) if pool_recalls else 0.0,
                "top3_constraint_hit_rate": round(sum(constraint_hit_rates) / len(constraint_hit_rates), 4)
                if constraint_hit_rates
                else 0.0,
                "top3_relevance": round(sum(relevance_scores) / len(relevance_scores), 4)
                if relevance_scores
                else 0.0,
                "queries_with_relevant_top3": queries_with_relevant_top3,
                "query_count": len(queries),
                "average_runtime_seconds": round(runtime / len(queries), 4) if queries else round(runtime, 4),
                "queries": query_rows,
            }
        )

    write_json(args.output, payload)
    print_summary(payload)


def run_exact_signal_boosts(args: argparse.Namespace) -> None:
    actors = load_actor_documents(args.actors, representation=args.representation)
    queries = load_queries(args.queries)
    payload = {
        "experiment": "exact-signal-boosts",
        "metric": "top3_constraint_hit_rate",
        "top_k": args.top_k,
        "candidate_pool_size": args.candidate_pool_size,
        "representation": args.representation,
        "variants": [],
    }

    for variant_name, use_signal_boosts in SIGNAL_BOOST_VARIANTS:
        started = time.perf_counter()
        retriever = HybridRetriever.build(
            actors,
            cache_dir=args.cache_dir,
            candidate_pool_size=args.candidate_pool_size,
            use_signal_boosts=use_signal_boosts,
        )
        query_rows = []
        relevance_scores: list[float] = []
        constraint_hit_rates: list[float] = []
        queries_with_relevant_top3 = 0

        for query in queries:
            results = retriever.search(query, top_k=args.top_k)
            row = score_query(query, results)
            query_rows.append(row)
            relevance_scores.append(row["top3_relevance"])
            constraint_hit_rates.append(row["top3_constraint_hit_rate"])
            if row["relevant_in_top3"]:
                queries_with_relevant_top3 += 1

        runtime = time.perf_counter() - started
        payload["variants"].append(
            {
                "name": variant_name,
                "signal_boosts_enabled": use_signal_boosts,
                "embedder": retriever.embedder.name,
                "retrieval_model": retriever.retrieval_model,
                "top3_relevance": round(sum(relevance_scores) / len(relevance_scores), 4)
                if relevance_scores
                else 0.0,
                "top3_constraint_hit_rate": round(sum(constraint_hit_rates) / len(constraint_hit_rates), 4)
                if constraint_hit_rates
                else 0.0,
                "queries_with_relevant_top3": queries_with_relevant_top3,
                "query_count": len(queries),
                "average_runtime_seconds": round(runtime / len(queries), 4) if queries else round(runtime, 4),
                "queries": query_rows,
            }
        )

    write_json(args.output, payload)
    print_summary(payload)


def score_query(query: str, results: list[RankedResult]) -> dict[str, object]:
    labels = EXPECTED_LABELS.get(query, ())
    top3 = results[:3]
    scored_results = []
    relevant_count = 0
    matched_label_count = 0

    for result in top3:
        matched_labels = tuple(label for label in labels if actor_matches_label(result.actor, label))
        matched_label_count += len(matched_labels)
        relevant = bool(labels) and len(matched_labels) == len(labels)
        if relevant:
            relevant_count += 1
        scored_results.append(
            {
                "actor_id": result.actor.actor_id,
                "name": result.actor.name,
                "score": round(result.score, 4),
                "semantic_score": round(result.semantic_score, 4),
                "retrieval_score": round(result.retrieval_score, 4),
                "matched_labels": matched_labels,
                "relevant": relevant,
            }
        )

    return {
        "query": query,
        "expected_labels": labels,
        "top3_relevance": round(relevant_count / 3, 4),
        "top3_constraint_hit_rate": round(matched_label_count / (len(labels) * 3), 4) if labels else 0.0,
        "relevant_in_top3": relevant_count > 0,
        "results": scored_results,
    }


def score_candidate_pool(
    query: str,
    actors: list[ActorDocument],
    candidates: list[RetrievalCandidate],
) -> dict[str, object]:
    labels = EXPECTED_LABELS.get(query, ())
    relevant_actor_ids = {
        actor.actor_id
        for actor in actors
        if labels and all(actor_matches_label(actor, label) for label in labels)
    }
    candidate_actor_ids = {candidate.actor.actor_id for candidate in candidates}
    relevant_in_pool = sorted(relevant_actor_ids.intersection(candidate_actor_ids))
    recall = len(relevant_in_pool) / len(relevant_actor_ids) if relevant_actor_ids else 0.0
    return {
        "total_relevant_actors": len(relevant_actor_ids),
        "relevant_candidates_in_pool": len(relevant_in_pool),
        "candidate_pool_recall": round(recall, 4),
        "relevant_candidate_actor_ids": relevant_in_pool,
    }


def actor_matches_label(actor: ActorDocument, label: str) -> bool:
    text = normalize_text(
        " ".join(
            [
                actor.name,
                actor.headline,
                actor.bio,
                actor.current_title,
                actor.current_company,
                " ".join(actor.work_companies),
                " ".join(actor.work_titles),
                " ".join(actor.education),
                " ".join(sorted(actor.derived_tags)),
            ]
        )
    )
    tags = set(actor.derived_tags)
    work_companies = {normalize_text(company) for company in actor.work_companies}

    if label == "founder":
        return "founder" in tags or "founder" in text or "cofounder" in text or "co founder" in text
    if label == "san_francisco":
        return location_matches("san francisco", actor)
    if label == "bengaluru":
        return location_matches("bengaluru", actor)
    if label == "google":
        return (
            any(company_matches("google", company) for company in work_companies)
            or any(company_mentioned_in_work_context("google", title) for title in actor.work_titles)
            or " ex-google" in f" {text}"
            or "ex google" in text
        )
    if label == "marketing":
        return "marketing" in tags or "marketing" in text or "go to market" in text
    if label == "fintech":
        return "fintech" in tags or "fintech" in text
    if label == "machine_learning":
        return "machine learning" in tags or "artificial intelligence" in tags or "machine learning" in text
    if label == "mentor":
        return bool({"mentor", "advisor"}.intersection(tags)) or "mentor" in text or "advisor" in text
    if label == "startup":
        return "startup" in tags or "startup" in text or "founder" in text
    if label == "computer_vision":
        return "computer vision" in tags or "computer vision" in text or "vision ai" in text
    return False


def write_json(path: str | Path, payload: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def parse_pool_sizes(raw: str) -> list[int]:
    values = []
    for item in raw.split(","):
        value = item.strip()
        if not value:
            continue
        size = int(value)
        if size <= 0:
            raise ValueError("Candidate pool sizes must be positive integers.")
        values.append(size)
    return values or list(DEFAULT_POOL_SIZES)


def parse_csv_values(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def compare_variant_rankings(variants: list[dict[str, object]]) -> list[dict[str, object]]:
    if len(variants) < 2:
        return []
    baseline = variants[0]
    comparison = variants[1]
    baseline_queries = {
        row["query"]: [result["actor_id"] for result in row["results"]]
        for row in baseline.get("queries", [])
        if isinstance(row, dict)
    }
    changes = []
    for row in comparison.get("queries", []):
        if not isinstance(row, dict):
            continue
        query = row.get("query")
        if not isinstance(query, str):
            continue
        comparison_actor_ids = [result["actor_id"] for result in row.get("results", [])]
        baseline_actor_ids = baseline_queries.get(query)
        if baseline_actor_ids is not None and baseline_actor_ids != comparison_actor_ids:
            changes.append(
                {
                    "query": query,
                    str(baseline.get("name")): baseline_actor_ids,
                    str(comparison.get("name")): comparison_actor_ids,
                }
            )
    return changes


def print_summary(payload: dict[str, object]) -> None:
    rows = payload.get("representations") or payload.get("variants")
    if not isinstance(rows, list):
        return
    print(str(payload.get("experiment", "experiment")).replace("-", " ").title())
    if payload.get("experiment") == "true-cosine-vs-dot-product":
        print("variant\ttop3_relevance\ttop3_constraint_hit_rate\tqueries_with_relevant_top3\tavg_runtime_seconds")
    elif payload.get("experiment") == "embedding-model":
        print(
            "variant\tstatus\ttop3_relevance\ttop3_constraint_hit_rate\tqueries_with_relevant_top3\t"
            "avg_runtime_seconds\tsetup_friction"
        )
    elif payload.get("experiment") == "reranker-on-off":
        print(
            "variant\ttop3_relevance\ttop3_constraint_hit_rate\tqueries_with_relevant_top3\t"
            "reranker_calls\tavg_runtime_seconds"
        )
    elif payload.get("metric") == "candidate_pool_recall":
        print(
            "variant\tcandidate_pool_recall\ttop3_constraint_hit_rate\ttop3_relevance\t"
            "queries_with_relevant_top3\tavg_runtime_seconds"
        )
    elif payload.get("metric") == "top3_constraint_hit_rate":
        print("variant\ttop3_constraint_hit_rate\ttop3_relevance\tqueries_with_relevant_top3\tavg_runtime_seconds")
    else:
        print("variant\ttop3_relevance\tqueries_with_relevant_top3\tavg_runtime_seconds")
    for row in rows:
        if not isinstance(row, dict):
            continue
        if payload.get("experiment") == "true-cosine-vs-dot-product":
            print(
                "\t".join(
                    [
                        str(row.get("name")),
                        str(row.get("top3_relevance")),
                        str(row.get("top3_constraint_hit_rate")),
                        f"{row.get('queries_with_relevant_top3')}/{row.get('query_count')}",
                        str(row.get("average_runtime_seconds")),
                    ]
                )
            )
        elif payload.get("experiment") == "embedding-model":
            print(
                "\t".join(
                    [
                        str(row.get("name")),
                        str(row.get("status")),
                        str(row.get("top3_relevance")),
                        str(row.get("top3_constraint_hit_rate")),
                        f"{row.get('queries_with_relevant_top3')}/{row.get('query_count')}",
                        str(row.get("average_runtime_seconds")),
                        str(row.get("setup_friction")),
                    ]
                )
            )
        elif payload.get("experiment") == "reranker-on-off":
            print(
                "\t".join(
                    [
                        str(row.get("name")),
                        str(row.get("top3_relevance")),
                        str(row.get("top3_constraint_hit_rate")),
                        f"{row.get('queries_with_relevant_top3')}/{row.get('query_count')}",
                        str(row.get("estimated_reranker_calls")),
                        str(row.get("average_runtime_seconds")),
                    ]
                )
            )
        elif payload.get("metric") == "candidate_pool_recall":
            print(
                "\t".join(
                    [
                        str(row.get("name")),
                        str(row.get("candidate_pool_recall")),
                        str(row.get("top3_constraint_hit_rate")),
                        str(row.get("top3_relevance")),
                        f"{row.get('queries_with_relevant_top3')}/{row.get('query_count')}",
                        str(row.get("average_runtime_seconds")),
                    ]
                )
            )
        elif payload.get("metric") == "top3_constraint_hit_rate":
            print(
                "\t".join(
                    [
                        str(row.get("name")),
                        str(row.get("top3_constraint_hit_rate")),
                        str(row.get("top3_relevance")),
                        f"{row.get('queries_with_relevant_top3')}/{row.get('query_count')}",
                        str(row.get("average_runtime_seconds")),
                    ]
                )
            )
        else:
            print(
                "\t".join(
                    [
                        str(row.get("name")),
                        str(row.get("top3_relevance")),
                        f"{row.get('queries_with_relevant_top3')}/{row.get('query_count')}",
                        str(row.get("average_runtime_seconds")),
                    ]
                )
            )


def main() -> None:
    try:
        run(build_parser().parse_args())
    except OpenRouterError as exc:
        print(f"OpenRouter configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
