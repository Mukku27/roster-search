from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Literal

from .embeddings import Embedder, get_embedder, load_or_create_embeddings
from .models import ActorDocument, ParsedQuery, RankedResult
from .openrouter import OpenRouterClient, OpenRouterError
from .query_parser import parse_query
from .text_utils import min_max_normalize, normalize_text, tokenize


SimilarityMetric = Literal["cosine", "dot_product"]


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
    client: OpenRouterClient
    retrieval_model: str
    candidate_pool_size: int = 12
    use_signal_boosts: bool = True
    use_reranker: bool = True
    similarity_metric: SimilarityMetric = "cosine"

    @classmethod
    def build(
        cls,
        actors: list[ActorDocument],
        cache_dir: str = ".cache/embeddings",
        embedder: Embedder | None = None,
        client: OpenRouterClient | None = None,
        retrieval_model: str | None = None,
        candidate_pool_size: int = 12,
        use_signal_boosts: bool = True,
        use_reranker: bool = True,
        similarity_metric: SimilarityMetric = "cosine",
    ) -> "HybridRetriever":
        client = client or OpenRouterClient()
        embedder = embedder or get_embedder()
        texts = [actor.search_text for actor in actors]
        actor_vectors = load_or_create_embeddings(texts, embedder, cache_dir)
        return cls(
            actors=actors,
            embedder=embedder,
            actor_vectors=actor_vectors,
            client=client,
            retrieval_model=retrieval_model or client.config.retrieval_model,
            candidate_pool_size=candidate_pool_size,
            use_signal_boosts=use_signal_boosts,
            use_reranker=use_reranker,
            similarity_metric=similarity_metric,
        )

    def search(self, query: str, top_k: int = 5) -> list[RankedResult]:
        parsed = parse_query(query)
        candidates = self._shortlist(parsed)

        if self.use_reranker:
            llm_rankings = self._rerank_with_llm(parsed, candidates, top_k=top_k)
            if llm_rankings:
                return llm_rankings

        return rank_candidates_without_llm(candidates, top_k=top_k)

    def shortlist(self, query: str) -> list[RetrievalCandidate]:
        return self._shortlist(parse_query(query))

    def _shortlist(self, parsed: ParsedQuery) -> list[RetrievalCandidate]:
        query_vector = self.embedder.encode([parsed.expanded])[0]
        semantic_scores = similarity_scores(query_vector, self.actor_vectors, self.similarity_metric)
        shortlist_scores = [
            semantic_score + (signal_boost(parsed, actor) if self.use_signal_boosts else 0.0)
            for semantic_score, actor in zip(semantic_scores, self.actors, strict=True)
        ]

        candidate_indices = sorted(range(len(self.actors)), key=lambda index: shortlist_scores[index], reverse=True)[
            : self.candidate_pool_size
        ]
        candidates = [
            RetrievalCandidate(
                actor=self.actors[index],
                semantic_score=semantic_scores[index],
                shortlist_score=shortlist_scores[index],
                summary=build_actor_summary(self.actors[index]),
            )
            for index in candidate_indices
        ]
        return candidates

    def _rerank_with_llm(
        self,
        parsed: ParsedQuery,
        candidates: list[RetrievalCandidate],
        top_k: int,
    ) -> list[RankedResult]:
        if not candidates:
            return []

        messages = [
            {
                "role": "system",
                "content": (
                    "You rank people for a recruiting/search query. "
                    "Use the candidate details, especially names, headlines, titles, companies, locations, and tags. "
                    "Return strictly valid JSON with this shape: "
                    "{\"results\":[{\"actor_id\":\"string\",\"score\":0-1,\"evidence\":[\"string\"]}]}. "
                    "Sort results from best to worst. Use only the provided candidates. "
                    "Return exactly the requested number of results."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "query": parsed.original,
                        "expanded_query": parsed.expanded,
                        "result_count": top_k,
                        "signals": {
                            "locations": sorted(parsed.locations),
                            "companies": sorted(parsed.companies),
                            "roles": sorted(parsed.roles),
                            "skills": sorted(parsed.skills),
                            "intents": sorted(parsed.intents),
                        },
                        "candidates": [
                            {
                                "actor_id": candidate.actor.actor_id,
                                "name": candidate.actor.name,
                                "headline": candidate.actor.headline,
                                "location": candidate.actor.location_raw,
                                "current_title": candidate.actor.current_title,
                                "current_company": candidate.actor.current_company,
                                "work_companies": list(candidate.actor.work_companies),
                                "derived_tags": sorted(candidate.actor.derived_tags),
                                "semantic_score": round(candidate.semantic_score, 4),
                                "summary": candidate.summary,
                            }
                            for candidate in candidates
                        ],
                    },
                    indent=2,
                ),
            },
        ]

        payload = self._request_rerank_payload(messages)
        if payload is None:
            return []

        rows = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return []

        candidate_map = {candidate.actor.actor_id: candidate for candidate in candidates}
        ranked: list[RankedResult] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            actor_id = str(row.get("actor_id") or "")
            candidate = candidate_map.get(actor_id)
            if candidate is None:
                continue
            score = clamp_score(row.get("score"))
            evidence = row.get("evidence")
            if isinstance(evidence, list):
                evidence_tuple = tuple(str(item) for item in evidence if str(item).strip())
            else:
                evidence_tuple = ()
            ranked.append(
                RankedResult(
                    actor=candidate.actor,
                    score=combine_scores(candidate.semantic_score, score),
                    semantic_score=candidate.semantic_score,
                    retrieval_score=score,
                    evidence=evidence_tuple,
                )
            )

        if not ranked:
            return []

        ranked.sort(key=lambda result: result.score, reverse=True)
        return ranked[:top_k]

    def _request_rerank_payload(self, messages: list[dict[str, object]]) -> dict[str, object] | None:
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                content = self.client.chat_completion(
                messages,
                model=self.retrieval_model,
                temperature=0.0,
                max_tokens=1200,
                response_format={"type": "json_object"},
            )
                return extract_json_payload(content)
            except (OpenRouterError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt == 0:
                    messages = [
                        *messages,
                        {
                            "role": "user",
                            "content": (
                                "The previous response was not parseable as the required JSON object. "
                                "Return only valid JSON with a top-level results array and no markdown."
                            ),
                        },
                    ]
        if last_error is not None:
            return None
        return None


def rank_candidates_without_llm(candidates: list[RetrievalCandidate], top_k: int) -> list[RankedResult]:
    fallback: list[RankedResult] = []
    for candidate in candidates[:top_k]:
        score = clamp_score(candidate.shortlist_score)
        fallback.append(
            RankedResult(
                actor=candidate.actor,
                score=score,
                semantic_score=candidate.semantic_score,
                retrieval_score=0.0,
                evidence=(
                    f"semantic:{candidate.semantic_score:.4f}",
                    f"shortlist:{score:.4f}",
                ),
            )
        )
    fallback.sort(key=lambda result: result.score, reverse=True)
    return fallback[:top_k]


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
    dot_product = sum(a * b for a, b in zip(left, right, strict=False))
    return dot_product / (left_norm * right_norm)


def dot_product_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=False))


def similarity_scores(
    query_vector: list[float],
    actor_vectors: list[list[float]],
    metric: SimilarityMetric,
) -> list[float]:
    if metric == "cosine":
        return [normalize_score(cosine_similarity(query_vector, vector)) for vector in actor_vectors]
    if metric == "dot_product":
        return min_max_normalize([dot_product_similarity(query_vector, vector) for vector in actor_vectors])
    raise ValueError(f"Unsupported similarity metric: {metric}")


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
    if requested_tags and actor.derived_tags.intersection(requested_tags):
        boost += 0.10 * min(len(actor.derived_tags.intersection(requested_tags)), 3)

    return boost


def company_matches(requested_company: str, actor_company: str) -> bool:
    requested = normalize_text(requested_company)
    actual = normalize_text(actor_company)
    if not requested or not actual:
        return False
    return requested == actual or requested in tokenize(actual)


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


def combine_scores(semantic_score: float, retrieval_score: float) -> float:
    return max(0.0, min(1.0, 0.35 * semantic_score + 0.65 * retrieval_score))


def clamp_score(value: object) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))


def extract_json_payload(text: str) -> dict[str, object]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in OpenRouter response.")
    return json.loads(stripped[start : end + 1])


def normalize_location(value: object) -> str:
    return str(value or "").strip().lower()
