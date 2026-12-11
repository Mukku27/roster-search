"""Exact hybrid retrieval: dense similarity, BM25, and structured facets.

The directory checked in with this project is small, so every profile is
scored. The embedder is replaceable; BM25 and the feature layer do not care
which model produced the vectors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .bm25 import BM25Index, normalize_scores
from .embeddings import Embedder, get_embedder, load_or_create_embeddings
from .facets import company_vocabulary, parse_query
from .features import feature_hits
from .models import ActorDocument, ParsedQuery, RankedResult
from .text import content_tokens

# Dense similarity and normalized BM25 are both in [0, 1]. These weights leave
# room for facet bonuses so a fully matched profile does not clamp to 1.0.
DENSE_WEIGHT = 0.55
LEXICAL_WEIGHT = 0.20


@dataclass(frozen=True)
class ScoringWeights:
    """Channel coefficients. The default is the published hybrid ranker."""

    dense: float = DENSE_WEIGHT
    lexical: float = LEXICAL_WEIGHT
    facet_scale: float = 1.0


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not math.isfinite(left_norm) or not math.isfinite(right_norm) or left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    value = sum(left_value * right_value for left_value, right_value in zip(left, right, strict=True)) / (
        left_norm * right_norm
    )
    if not math.isfinite(value):
        return 0.0
    return value


def dense_similarity(left: list[float], right: list[float]) -> float:
    """Map cosine from [-1, 1] onto [0, 1] so it can be added to facet weights."""

    return (cosine_similarity(left, right) + 1.0) / 2.0


def clamp_score(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


@dataclass
class HybridRetriever:
    actors: list[ActorDocument]
    embedder: Embedder
    actor_vectors: list[list[float]]
    lexical_index: BM25Index
    company_names: tuple[str, ...]

    @classmethod
    def build(
        cls,
        actors: list[ActorDocument],
        cache_dir: str | Path = ".cache/embeddings",
        embedder: Embedder | None = None,
    ) -> HybridRetriever:
        chosen = embedder or get_embedder()
        vectors = load_or_create_embeddings([actor.search_text for actor in actors], chosen, cache_dir)
        companies: list[str] = []
        for actor in actors:
            companies.extend((actor.current_company, *actor.work_companies))
        return cls(
            actors=actors,
            embedder=chosen,
            actor_vectors=vectors,
            lexical_index=BM25Index([content_tokens(actor.search_text) for actor in actors]),
            company_names=company_vocabulary(companies),
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        weights: ScoringWeights | None = None,
    ) -> list[RankedResult]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        return self.rank(query, weights=weights)[:top_k]

    def rank(self, query: str, weights: ScoringWeights | None = None) -> list[RankedResult]:
        return self._rank(parse_query(query, company_names=self.company_names), weights)

    def _rank(self, parsed: ParsedQuery, weights: ScoringWeights | None = None) -> list[RankedResult]:
        chosen = weights or ScoringWeights()
        query_vector = self.embedder.encode([parsed.expanded], input_type="search_query")[0]
        lexical_scores = normalize_scores(self.lexical_index.scores(content_tokens(parsed.expanded)))
        rows: list[tuple[float, float, float, ActorDocument, tuple[str, ...]]] = []
        for actor, vector, lexical_score in zip(self.actors, self.actor_vectors, lexical_scores, strict=True):
            dense_score = dense_similarity(query_vector, vector)
            hits = feature_hits(parsed, actor)
            raw = (
                chosen.dense * dense_score
                + chosen.lexical * lexical_score
                + chosen.facet_scale * sum(hit.weight for hit in hits)
            )
            evidence = (f"dense:{dense_score:.4f}", f"lexical:{lexical_score:.4f}", *(hit.key for hit in hits))
            rows.append((raw, dense_score, lexical_score, actor, evidence))
        rows.sort(key=lambda row: (-row[0], row[3].actor_id))
        return [
            RankedResult(
                actor=actor,
                score=clamp_score(raw),
                dense_score=dense_score,
                lexical_score=lexical_score,
                evidence=evidence,
            )
            for raw, dense_score, lexical_score, actor, evidence in rows
        ]
