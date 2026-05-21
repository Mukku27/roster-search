from __future__ import annotations

import math
from dataclasses import dataclass

from .embeddings import Embedder, get_embedder, load_or_create_embeddings
from .models import ActorDocument, ParsedQuery, RankedResult
from .query_parser import parse_query
from .text_utils import normalize_text, tokenize


DEFAULT_CANDIDATE_POOL_SIZE = 12


@dataclass(frozen=True)
class RetrievalCandidate:
    actor: ActorDocument
    semantic_score: float
    shortlist_score: float
    summary: str


@dataclass
class HybridRetriever:
    actors: list[ActorDocument]
    embedder: Embedder
    actor_vectors: list[list[float]]
    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE

    @classmethod
    def build(
        cls,
        actors: list[ActorDocument],
        cache_dir: str = ".cache/embeddings",
        embedder: Embedder | None = None,
        candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE,
    ) -> "HybridRetriever":
        embedder = embedder or get_embedder()
        texts = [actor.search_text for actor in actors]
        actor_vectors = load_or_create_embeddings(texts, embedder, cache_dir)
        return cls(
            actors=actors,
            embedder=embedder,
            actor_vectors=actor_vectors,
            candidate_pool_size=candidate_pool_size,
        )

    def search(self, query: str, top_k: int = 5) -> list[RankedResult]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if top_k > self.candidate_pool_size:
            raise ValueError(
                f"top_k={top_k} exceeds candidate_pool_size={self.candidate_pool_size}. "
                "Use a smaller top_k or build the retriever with a larger candidate_pool_size."
            )
        return rank_candidates(self._shortlist(parse_query(query)), top_k=top_k)

    def shortlist(self, query: str) -> list[RetrievalCandidate]:
        return self._shortlist(parse_query(query))

    def _shortlist(self, parsed: ParsedQuery) -> list[RetrievalCandidate]:
        query_vector = self.embedder.encode([parsed.expanded])[0]
        semantic_scores = similarity_scores(query_vector, self.actor_vectors)
        shortlist_scores = [
            semantic_score + signal_boost(parsed, actor)
            for semantic_score, actor in zip(semantic_scores, self.actors, strict=True)
        ]
        candidate_indices = sorted(range(len(self.actors)), key=lambda index: shortlist_scores[index], reverse=True)[
            : self.candidate_pool_size
        ]
        return [
            RetrievalCandidate(
                actor=self.actors[index],
                semantic_score=semantic_scores[index],
                shortlist_score=shortlist_scores[index],
                summary=build_actor_summary(self.actors[index]),
            )
            for index in candidate_indices
        ]


def rank_candidates(candidates: list[RetrievalCandidate], top_k: int) -> list[RankedResult]:
    ranked = []
    score_denominator = max([1.0, *(candidate.shortlist_score for candidate in candidates)])
    for candidate in candidates:
        score = clamp_score(candidate.shortlist_score / score_denominator)
        ranked.append(
            RankedResult(
                actor=candidate.actor,
                score=score,
                semantic_score=candidate.semantic_score,
                retrieval_score=score,
                evidence=(
                    f"semantic:{candidate.semantic_score:.4f}",
                    f"hybrid:{candidate.shortlist_score:.4f}",
                ),
            )
        )
    ranked.sort(key=lambda result: result.score, reverse=True)
    return ranked[:top_k]


def build_actor_summary(actor: ActorDocument) -> str:
    parts = [
        actor.name,
        actor.headline,
        actor.current_title,
        actor.current_company,
        actor.location_raw,
        " ".join(actor.work_companies),
        " ".join(actor.work_titles),
        " ".join(actor.education),
        " ".join(sorted(actor.derived_tags)),
    ]
    return " | ".join(part for part in parts if part)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=False)) / (left_norm * right_norm)


def similarity_scores(query_vector: list[float], actor_vectors: list[list[float]]) -> list[float]:
    return [normalize_score(cosine_similarity(query_vector, vector)) for vector in actor_vectors]


def location_matches(location: str, actor: ActorDocument) -> bool:
    location = normalize_location(location)
    if location == "bengaluru":
        return bool({"bengaluru", "bangalore", "blr"}.intersection(actor.location_terms))
    if location == "san francisco":
        return bool({"san francisco", "sf", "san fran", "bay area"}.intersection(actor.location_terms))
    return location in actor.location_terms or location in normalize_location(actor.location_raw)


def signal_boost(parsed: ParsedQuery, actor: ActorDocument) -> float:
    boost = 0.0

    if parsed.locations and any(location_matches(location, actor) for location in parsed.locations):
        boost += 0.12

    company_terms = [actor.current_company, *actor.work_companies]
    company_context_terms = [actor.headline, *actor.work_titles]
    company_signal_matches = parsed.companies and (
        any(
            company_matches(requested_company, actor_company)
            for requested_company in parsed.companies
            for actor_company in company_terms
        )
        or any(
            company_mentioned_in_work_context(requested_company, context)
            for requested_company in parsed.companies
            for context in company_context_terms
        )
    )
    if company_signal_matches:
        boost += 0.14

    actor_role_text = " ".join([actor.current_title, *actor.work_titles])
    role_terms = set(actor.derived_tags)
    if "founder" in normalize_text(actor_role_text):
        role_terms.add("founder")
    if parsed.roles and role_terms.intersection(parsed.roles):
        boost += 0.12

    requested_tags = set(parsed.skills).union(parsed.intents)
    matching_tags = actor.derived_tags.intersection(requested_tags)
    if matching_tags:
        boost += 0.10 * min(len(matching_tags), 3)

    if matches_skill_intent_requirements(parsed, actor):
        boost += 0.10

    return boost


def matches_skill_intent_requirements(parsed: ParsedQuery, actor: ActorDocument) -> bool:
    if not parsed.skills:
        return False

    skill_match = bool(actor.derived_tags.intersection(parsed.skills))
    if not skill_match:
        return False

    intent_groups = []
    if {"mentor", "advisor"}.intersection(parsed.intents):
        intent_groups.append({"mentor", "advisor"})
    if "startup" in parsed.intents:
        intent_groups.append({"startup"})
    if {"fundraising", "raise funding"}.intersection(parsed.intents):
        intent_groups.append({"fundraising"})

    if not intent_groups:
        return False
    return all(actor.derived_tags.intersection(group) for group in intent_groups)


def company_matches(requested_company: str, actor_company: str) -> bool:
    requested = normalize_text(requested_company)
    actual = normalize_text(actor_company)
    if not requested or not actual:
        return False
    return requested == actual or requested in actual or requested in tokenize(actual)


def company_mentioned_in_work_context(requested_company: str, text: str) -> bool:
    requested = normalize_text(requested_company)
    actual = normalize_text(text)
    if not requested or requested not in tokenize(actual):
        return False
    return any(
        marker in actual
        for marker in [
            f"at {requested}",
            f"ex {requested}",
            f"ex-{requested}",
            f"worked at {requested}",
            f"from {requested}",
        ]
    )


def normalize_score(value: float) -> float:
    return (value + 1.0) / 2.0


def clamp_score(value: object) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))


def normalize_location(value: object) -> str:
    return str(value or "").strip().lower()
