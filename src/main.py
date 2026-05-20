from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data_loader import load_actor_documents, load_queries
from .openrouter import OpenRouterError
from .retriever import HybridRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OpenRouter-backed actor retrieval.")
    parser.add_argument("--actors", default="random_actors.json", help="Path to actor JSON input.")
    parser.add_argument("--queries", default="queries.csv", help="Path to query CSV input.")
    parser.add_argument("--output", default="outputs/results.json", help="Path for required JSON output.")
    parser.add_argument("--debug-output", default="outputs/debug_rankings.json", help="Path for optional debug output.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of actors to return per query.")
    parser.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    parser.add_argument(
        "--representation",
        choices=["profile", "full"],
        default="full",
        help="Actor text representation used for embeddings.",
    )
    parser.add_argument(
        "--disable-signal-boosts",
        action="store_true",
        help="Disable deterministic exact-match boosts during candidate shortlisting.",
    )
    parser.add_argument(
        "--disable-reranker",
        action="store_true",
        help="Disable OpenRouter chat reranking and return deterministic shortlist ranking.",
    )
    parser.add_argument(
        "--similarity-metric",
        choices=["cosine", "dot_product"],
        default="cosine",
        help="Vector similarity metric used for candidate shortlisting.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    actors = load_actor_documents(args.actors, representation=args.representation)
    queries = load_queries(args.queries)
    retriever = HybridRetriever.build(
        actors,
        cache_dir=args.cache_dir,
        use_signal_boosts=not args.disable_signal_boosts,
        use_reranker=not args.disable_reranker,
        similarity_metric=args.similarity_metric,
    )

    output = []
    debug_output = []
    for query in queries:
        results = retriever.search(query, top_k=args.top_k)
        output.append(
            {
                "query": query,
                "results": [
                    {"actor_id": result.actor.actor_id, "score": round(result.score, 4)}
                    for result in results
                ],
            }
        )
        debug_output.append(
            {
                "query": query,
                "embedder": retriever.embedder.name,
                "retrieval_model": retriever.retrieval_model,
                "signal_boosts_enabled": retriever.use_signal_boosts,
                "reranker_enabled": retriever.use_reranker,
                "similarity_metric": retriever.similarity_metric,
                "results": [
                    {
                        "actor_id": result.actor.actor_id,
                        "name": result.actor.name,
                        "headline": result.actor.headline,
                        "score": round(result.score, 4),
                        "semantic_score": round(result.semantic_score, 4),
                        "retrieval_score": round(result.retrieval_score, 4),
                        "evidence": list(result.evidence),
                    }
                    for result in results
                ],
            }
        )

    write_json(args.output, output)
    write_json(args.debug_output, debug_output)


def write_json(path: str | Path, payload: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def main() -> None:
    try:
        run(build_parser().parse_args())
    except OpenRouterError as exc:
        print(f"OpenRouter configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
