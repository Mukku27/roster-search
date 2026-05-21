"""Small, explicit query parser for the assignment's retrieval signals.

This is intentionally not a general-purpose natural-language parser. It extracts
high-value constraints from the provided query style and leaves the original
query text in place so embeddings can handle unsupported wording.
"""

from __future__ import annotations

import re

from .models import ParsedQuery
from .text_utils import normalize_text


COMPANY_ALIASES = {
    "google": "google",
    "google brain": "google",
    "google research": "google research",
}

LOCATION_ALIASES = {
    "blr": "bengaluru",
    "bangalore": "bengaluru",
    "bengaluru": "bengaluru",
    "sf": "san francisco",
    "san fran": "san francisco",
    "san francisco": "san francisco",
    "bay area": "san francisco",
}

SKILL_ALIASES = {
    "ml": ["machine learning", "artificial intelligence", "deep learning"],
    "machine learning": ["machine learning", "artificial intelligence"],
    "ai": ["artificial intelligence", "machine learning"],
    "vison": ["vision", "computer vision"],
    "vision": ["vision", "computer vision"],
    "computer vision": ["computer vision"],
    "fintech": ["fintech"],
    "marketing": ["marketing", "growth marketing", "go to market"],
}

ROLE_ALIASES = {
    "founder": "founder",
    "founders": "founder",
    "co founder": "founder",
    "cofounder": "founder",
}

INTENT_ALIASES = {
    "mentor": ["mentor", "advisor"],
    "mentorship": ["mentor", "advisor"],
    "startup": ["startup"],
    "fundraising": ["fundraising", "raise funding"],
}


def _contains_term(text: str, term: str) -> bool:
    term = normalize_text(term)
    if " " in term:
        return term in text
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def parse_query(query: str) -> ParsedQuery:
    """Extract ranking signals and build an expanded embedding query.

    Supported hard signals are locations, companies, roles, skills, and intents.
    Everything else remains in the expanded query as soft semantic context.
    """
    norm = normalize_text(query)
    expansions: list[str] = [query]
    locations: set[str] = set()
    companies: set[str] = set()
    roles: set[str] = set()
    skills: set[str] = set()
    intents: set[str] = set()

    for alias, canonical in LOCATION_ALIASES.items():
        if _contains_term(norm, alias):
            locations.add(canonical)
            expansions.append(canonical)

    for alias, canonical in COMPANY_ALIASES.items():
        if _contains_term(norm, alias):
            companies.add(canonical)
            expansions.append(canonical)

    for alias, canonical in ROLE_ALIASES.items():
        if _contains_term(norm, alias):
            roles.add(canonical)
            expansions.append(canonical)

    for alias, values in SKILL_ALIASES.items():
        if _contains_term(norm, alias):
            skills.update(values)
            expansions.extend(values)

    for alias, values in INTENT_ALIASES.items():
        if _contains_term(norm, alias):
            intents.update(values)
            expansions.extend(values)

    if "worked at" in norm or "ex " in norm or "ex-" in norm:
        intents.add("past_company")

    if "good with" in norm:
        intents.add("skill_match")

    if "someone who can mentor" in norm:
        intents.update({"mentor", "advisor"})
        expansions.extend(["mentor", "advisor", "angel investor", "helping founders"])

    expanded = " ".join(dict.fromkeys(part for part in expansions if part))
    return ParsedQuery(
        original=query,
        expanded=expanded,
        locations=frozenset(locations),
        companies=frozenset(companies),
        roles=frozenset(roles),
        skills=frozenset(skills),
        intents=frozenset(intents),
    )
