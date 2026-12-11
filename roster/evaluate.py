"""Labeled evaluation for a ranked directory.

Precision, recall, MRR, and nDCG use the hand-labeled ids. Constraint hit
rate uses the same location, employer, and tag matchers as ranking, so it
measures coverage of the requested facets rather than a second judgment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .facets import INTENT_GROUPS, SKILL_GROUPS
from .features import company_matches_actor, location_matches
from .models import ActorDocument
from .ranker import DENSE_WEIGHT, LEXICAL_WEIGHT, HybridRetriever, ScoringWeights

ABLATION_PRESETS: dict[str, ScoringWeights] = {
    "dense_only": ScoringWeights(dense=1.0, lexical=0.0, facet_scale=0.0),
    "lexical_only": ScoringWeights(dense=0.0, lexical=1.0, facet_scale=0.0),
    "dense_lexical": ScoringWeights(dense=DENSE_WEIGHT, lexical=LEXICAL_WEIGHT, facet_scale=0.0),
    "facets_only": ScoringWeights(dense=0.0, lexical=0.0, facet_scale=1.0),
    "hybrid": ScoringWeights(),
}

_ABLATION_METRICS = (
    "precision_at_k",
    "recall_at_k",
    "recall_at_5",
    "mrr",
    "ndcg_at_k",
    "constraint_hit_rate",
)


def precision_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    _require_k(k)
    hits = sum(1 for actor_id in ranked[:k] if actor_id in relevant)
    return hits / k


def recall_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    _require_k(k)
    if not relevant:
        return 0.0
    hits = sum(1 for actor_id in ranked[:k] if actor_id in relevant)
    return hits / len(relevant)


def mean_reciprocal_rank(relevant: set[str], ranked: list[str]) -> float:
    for index, actor_id in enumerate(ranked, start=1):
        if actor_id in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """Binary nDCG. Gains are 1 for a labeled hit and 0 otherwise."""

    _require_k(k)
    ideal_hits = min(k, len(relevant))
    if ideal_hits == 0:
        return 0.0
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    discounted = 0.0
    for index, actor_id in enumerate(ranked[:k], start=1):
        if actor_id in relevant:
            discounted += 1.0 / math.log2(index + 1)
    return discounted / ideal


def constraint_hit_rate(top_actors: list[ActorDocument], constraints: list[dict[str, str]], k: int) -> float:
    _require_k(k)
    if not constraints:
        raise ValueError("A labeled query needs at least one constraint.")
    rates = []
    for constraint in constraints:
        hits = sum(1 for actor in top_actors[:k] if satisfies(actor, constraint))
        rates.append(hits / k)
    return sum(rates) / len(rates)


def satisfies(actor: ActorDocument, constraint: dict[str, str]) -> bool:
    kind = constraint["kind"]
    value = constraint["value"]
    if kind == "location":
        return location_matches(value, actor)
    if kind == "role":
        return value in actor.derived_tags
    if kind == "company":
        return company_matches_actor(value, actor)
    if kind == "skill":
        return bool(actor.derived_tags.intersection(_group(SKILL_GROUPS, value, kind)))
    if kind == "intent":
        return bool(actor.derived_tags.intersection(_group(INTENT_GROUPS, value, kind)))
    raise ValueError(f"Unknown constraint kind {kind!r}.")


def _group(groups: dict[str, frozenset[str]], value: str, kind: str) -> frozenset[str]:
    try:
        return groups[value]
    except KeyError as exc:
        raise ValueError(f"Unknown {kind} constraint {value!r}.") from exc


def profiles_matching_constraints(actors: list[ActorDocument], constraints: list[dict[str, str]]) -> set[str]:
    return {
        actor.actor_id
        for actor in actors
        if constraints and all(satisfies(actor, constraint) for constraint in constraints)
    }


def load_labels(path: str | Path) -> dict:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Label file not found: {file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {file_path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
        raise ValueError(f"Label file must contain a queries list: {file_path}")
    for item in payload["queries"]:
        if not item.get("query") or not isinstance(item.get("relevant_ids"), list):
            raise ValueError(f"Each labeled query needs a query and relevant_ids: {file_path}")
        if not item.get("constraints"):
            raise ValueError(f"Each labeled query needs constraints: {item.get('query')}")
    return payload


def evaluate_retriever(
    retriever: HybridRetriever,
    labels: dict,
    k: int,
    weights: ScoringWeights | None = None,
) -> dict:
    _require_k(k)
    per_query = []
    for item in labels["queries"]:
        ranked = retriever.rank(item["query"], weights=weights)
        ranked_ids = [result.actor.actor_id for result in ranked]
        relevant = set(item["relevant_ids"])
        per_query.append(
            {
                "query": item["query"],
                "relevant_count": len(relevant),
                "precision_at_k": _round(precision_at_k(relevant, ranked_ids, k)),
                "recall_at_k": _round(recall_at_k(relevant, ranked_ids, k)),
                "recall_at_5": _round(recall_at_k(relevant, ranked_ids, 5)),
                "mrr": _round(mean_reciprocal_rank(relevant, ranked_ids)),
                "ndcg_at_k": _round(ndcg_at_k(relevant, ranked_ids, k)),
                "constraint_hit_rate": _round(
                    constraint_hit_rate([result.actor for result in ranked], item["constraints"], k)
                ),
                "top_ids": ranked_ids[:k],
            }
        )
    return {
        "embedder": retriever.embedder.name,
        "k": k,
        "query_count": len(per_query),
        "precision_at_k": _mean(per_query, "precision_at_k"),
        "recall_at_k": _mean(per_query, "recall_at_k"),
        "recall_at_5": _mean(per_query, "recall_at_5"),
        "mrr": _mean(per_query, "mrr"),
        "ndcg_at_k": _mean(per_query, "ndcg_at_k"),
        "constraint_hit_rate": _mean(per_query, "constraint_hit_rate"),
        "queries": per_query,
    }


def evaluate_ablations(retriever: HybridRetriever, labels: dict, k: int) -> dict[str, dict[str, float]]:
    """Macro metrics for each channel preset. The hybrid preset is the default ranker."""

    _require_k(k)
    summary: dict[str, dict[str, float]] = {}
    for name, weights in ABLATION_PRESETS.items():
        report = evaluate_retriever(retriever, labels, k, weights=weights)
        summary[name] = {metric: float(report[metric]) for metric in _ABLATION_METRICS}
    return summary


def _mean(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return _round(sum(row[key] for row in rows) / len(rows))


def _round(value: float) -> float:
    return round(value, 4)


def _require_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1.")
