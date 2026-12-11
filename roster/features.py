"""Structured facet features.

These are hand-built ranking features, not a learned reranker. Each hit is
named so a result can show which constraint fired, and the weights stay small
enough that a strong embedding match can still outrank a partial facet match.
"""

from __future__ import annotations

from .facets import INTENT_GROUPS, LOCATION_GROUPS, SKILL_GROUPS
from .models import ActorDocument, FeatureHit, ParsedQuery
from .text import contains_term, normalize_text, tokenize

LOCATION_WEIGHT = 0.12
COMPANY_WEIGHT = 0.14
ROLE_WEIGHT = 0.12
SKILL_WEIGHT = 0.10
INTENT_WEIGHT = 0.08
COMPLETENESS_WEIGHT = 0.10


def feature_hits(parsed: ParsedQuery, actor: ActorDocument) -> tuple[FeatureHit, ...]:
    hits: list[FeatureHit] = []

    matched_locations = sorted(location for location in parsed.locations if location_matches(location, actor))
    if matched_locations:
        hits.append(FeatureHit(f"location:{matched_locations[0]}", LOCATION_WEIGHT))

    matched_companies = sorted(company for company in parsed.companies if company_matches_actor(company, actor))
    if matched_companies:
        hits.append(FeatureHit("company:" + ",".join(matched_companies), COMPANY_WEIGHT))

    if "founder" in parsed.roles and "founder" in actor.derived_tags:
        hits.append(FeatureHit("role:founder", ROLE_WEIGHT))

    for name in _matched_groups(parsed.skills, actor, SKILL_GROUPS):
        hits.append(FeatureHit(f"skill:{name}", SKILL_WEIGHT))
    for name in _matched_groups(parsed.intents, actor, INTENT_GROUPS):
        hits.append(FeatureHit(f"intent:{name}", INTENT_WEIGHT))

    if _complete(parsed, actor):
        hits.append(FeatureHit("completeness:skill+intent", COMPLETENESS_WEIGHT))
    return tuple(hits)


def feature_weight(parsed: ParsedQuery, actor: ActorDocument) -> float:
    return sum(hit.weight for hit in feature_hits(parsed, actor))


def location_matches(location: str, actor: ActorDocument) -> bool:
    canonical = normalize_text(location)
    aliases = LOCATION_GROUPS.get(canonical)
    if aliases is None:
        return canonical in actor.location_terms or canonical in normalize_text(actor.location_raw)
    return bool(set(aliases).intersection(actor.location_terms))


def company_matches_actor(requested_company: str, actor: ActorDocument) -> bool:
    for company in (actor.current_company, *actor.work_companies):
        if company_name_matches(requested_company, company):
            return True
    contexts = (actor.headline, *actor.work_titles, *actor.work_descriptions)
    return any(company_in_employment_context(requested_company, context) for context in contexts)


def company_name_matches(requested_company: str, actor_company: str) -> bool:
    requested = normalize_text(requested_company)
    actual = normalize_text(actor_company)
    if not requested or not actual:
        return False
    if requested == actual:
        return True
    if " " in requested:
        return f" {requested} " in f" {actual} "
    return requested in tokenize(actual)


def company_in_employment_context(requested_company: str, text: str) -> bool:
    requested = normalize_text(requested_company)
    actual = normalize_text(text)
    if not requested or not contains_term(actual, requested):
        return False
    return any(
        contains_term(actual, marker)
        for marker in (
            f"at {requested}",
            f"ex {requested}",
            f"worked at {requested}",
            f"from {requested}",
        )
    )


def _matched_groups(
    requested: frozenset[str],
    actor: ActorDocument,
    groups: dict[str, frozenset[str]],
) -> list[str]:
    matched: list[str] = []
    for name, members in groups.items():
        if requested.intersection(members) and actor.derived_tags.intersection(members):
            matched.append(name)
    return matched


def _complete(parsed: ParsedQuery, actor: ActorDocument) -> bool:
    requested_skills = [name for name, members in SKILL_GROUPS.items() if parsed.skills.intersection(members)]
    requested_intents = [name for name, members in INTENT_GROUPS.items() if parsed.intents.intersection(members)]
    if not requested_skills or not requested_intents:
        return False
    return all(actor.derived_tags.intersection(SKILL_GROUPS[name]) for name in requested_skills) and all(
        actor.derived_tags.intersection(INTENT_GROUPS[name]) for name in requested_intents
    )
