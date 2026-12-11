"""Command line entry points for batch ranking and single queries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from roster import __version__
from roster.corpus import load_actor_documents, load_queries, write_json
from roster.embeddings import get_embedder
from roster.evaluate import evaluate_ablations, evaluate_retriever, load_labels
from roster.models import RankedResult
from roster.openrouter import EmbeddingError
from roster.ranker import HybridRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roster",
        description="Rank people in a professional directory from natural-language queries.",
    )
    parser.add_argument("--version", action="version", version=f"roster {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="Rank every query in a CSV file.")
    _add_common_arguments(run_parser)
    run_parser.add_argument(
        "--queries",
        default=_default_data_path("queries.csv"),
        help="CSV file with a queries column.",
    )
    run_parser.add_argument("--output", default="outputs/results.json", help="Ranked JSON output.")
    run_parser.add_argument(
        "--debug-output",
        default="outputs/debug_rankings.json",
        help="Ranked JSON output with names and headlines.",
    )

    search_parser = commands.add_parser("search", help="Rank one query and print JSON.")
    _add_common_arguments(search_parser)
    search_parser.add_argument("query", help="Natural-language query.")

    eval_parser = commands.add_parser("eval", help="Score labeled queries and write a report.")
    _add_common_arguments(eval_parser, top_k=False)
    eval_parser.add_argument("--labels", default=_default_data_path("labels.json"), help="Labeled query file.")
    eval_parser.add_argument("--report", default="outputs/eval_report.json", help="Metric report path.")
    eval_parser.add_argument("--k", type=int, default=None, help="Cutoff. Defaults to the label file, then 3.")
    eval_parser.add_argument(
        "--ablation",
        action="store_true",
        help="Print the channel ablation table. The report stores the ablations either way.",
    )
    return parser


def _default_data_path(filename: str) -> str:
    """Find a checked-in data file from the working directory, then from the source tree."""

    cwd_path = Path.cwd() / "data" / filename
    if cwd_path.is_file():
        return str(cwd_path)
    packaged = Path(__file__).resolve().parents[1] / "data" / filename
    if packaged.is_file():
        return str(packaged)
    return f"data/{filename}"


def _add_common_arguments(parser: argparse.ArgumentParser, *, top_k: bool = True) -> None:
    parser.add_argument("--profiles", default=_default_data_path("profiles.json"), help="Directory JSON file.")
    if top_k:
        parser.add_argument("--top-k", type=int, default=5, help="Number of people to return for each query.")
    parser.add_argument("--cache-dir", default=".cache/embeddings", help="Embedding cache directory.")
    parser.add_argument(
        "--embedder",
        choices=("hashing", "openrouter"),
        default=None,
        help="Vector provider. Defaults to hashing, or ROSTER_EMBEDDER when that is set.",
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        retriever = build_retriever(args.profiles, args.embedder, args.cache_dir)
        if args.command == "run":
            run_batch(retriever, args.queries, args.output, args.debug_output, args.top_k)
        elif args.command == "search":
            payload = query_payload(args.query, retriever.search(args.query, top_k=args.top_k), retriever.embedder.name)
            json.dump(payload, sys.stdout, indent=2)
            sys.stdout.write("\n")
        elif args.command == "eval":
            run_eval(retriever, args.labels, args.report, args.k, show_ablation=args.ablation)
        else:
            parser.error(f"Unknown command {args.command}.")
    except EmbeddingError as exc:
        print(f"Embedding error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except (FileNotFoundError, ValueError) as exc:
        print(f"Invalid retrieval input: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def build_retriever(profiles: str, embedder_name: str | None, cache_dir: str) -> HybridRetriever:
    actors = load_actor_documents(profiles)
    if not actors:
        raise ValueError(f"No profiles found in {profiles}.")
    return HybridRetriever.build(actors, cache_dir=cache_dir, embedder=get_embedder(embedder_name))


def run_batch(
    retriever: HybridRetriever,
    queries_path: str,
    output_path: str,
    debug_path: str,
    top_k: int,
) -> None:
    queries = load_queries(queries_path)
    results = []
    debug = []
    for query in queries:
        ranked = retriever.search(query, top_k=top_k)
        block = query_payload(query, ranked, retriever.embedder.name)
        results.append(block)
        debug.append(
            {
                "query": query,
                "embedder": retriever.embedder.name,
                "results": [
                    {
                        "actor_id": result.actor.actor_id,
                        "name": result.actor.name,
                        "headline": result.actor.headline,
                        "score": round(result.score, 4),
                        "dense_score": round(result.dense_score, 4),
                        "lexical_score": round(result.lexical_score, 4),
                        "evidence": list(result.evidence),
                    }
                    for result in ranked
                ],
            }
        )
    write_json(output_path, results)
    write_json(debug_path, debug)


def run_eval(
    retriever: HybridRetriever,
    labels_path: str,
    report_path: str,
    k: int | None,
    show_ablation: bool = False,
) -> None:
    labels = load_labels(labels_path)
    cutoff = k if k is not None else int(labels.get("k", 3))
    report = evaluate_retriever(retriever, labels, cutoff)
    per_query = report.pop("queries")
    ablations = evaluate_ablations(retriever, labels, cutoff)
    report["ablations"] = ablations
    report["queries"] = per_query
    write_json(report_path, report)
    print(
        " ".join(
            [
                f"precision@{cutoff}={report['precision_at_k']:.4f}",
                f"recall@{cutoff}={report['recall_at_k']:.4f}",
                f"recall@5={report['recall_at_5']:.4f}",
                f"mrr={report['mrr']:.4f}",
                f"ndcg@{cutoff}={report['ndcg_at_k']:.4f}",
                f"constraint_hit_rate={report['constraint_hit_rate']:.4f}",
            ]
        )
    )
    if show_ablation:
        print(_format_ablation_table(ablations, cutoff))


def _format_ablation_table(ablations: dict[str, dict[str, float]], k: int) -> str:
    header = ("configuration", f"P@{k}", f"R@{k}", "R@5", "MRR", f"nDCG@{k}", "CHR")
    body = [
        (
            name,
            f"{metrics['precision_at_k']:.4f}",
            f"{metrics['recall_at_k']:.4f}",
            f"{metrics['recall_at_5']:.4f}",
            f"{metrics['mrr']:.4f}",
            f"{metrics['ndcg_at_k']:.4f}",
            f"{metrics['constraint_hit_rate']:.4f}",
        )
        for name, metrics in ablations.items()
    ]
    widths = [max(len(header[index]), *(len(row[index]) for row in body)) for index in range(len(header))]

    def format_row(cells: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells))

    divider = tuple("-" * width for width in widths)
    return "\n".join([format_row(header), format_row(divider), *(format_row(row) for row in body)])


def query_payload(query: str, ranked: list[RankedResult], embedder_name: str) -> dict[str, object]:
    return {
        "query": query,
        "embedder": embedder_name,
        "results": [
            {
                "actor_id": result.actor.actor_id,
                "score": round(result.score, 4),
                "evidence": list(result.evidence),
            }
            for result in ranked
        ],
    }
