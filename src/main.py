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
    return parser


def run(args: argparse.Namespace) -> None:
    actors = load_actor_documents(args.actors)
    queries = load_queries(args.queries)
    retriever = HybridRetriever.build(
        actors,
        cache_dir=args.cache_dir,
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
                "candidate_pool_size": retriever.candidate_pool_size,
                "signal_boosts_enabled": True,
                "similarity_metric": "cosine",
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
    except ValueError as exc:
        print(f"Invalid retrieval argument: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
