"""Controlled vocabulary for profile tags and query facets.

The tagger and the parser share one vocabulary. A word such as "ml" or
"vison" expands to the same canonical tags that indexing writes onto a
profile, so exact facet matches do not depend on the embedder.
"""

from __future__ import annotations

from collections.abc import Iterable

from .models import ParsedQuery
from .text import GENERIC_COMPANIES, STOPWORDS, contains_phrase, contains_term, normalize_text, tokenize


FINTECH_COMPANIES = frozenset(
    {
        "affirm",
        "brex",
        "chime",
        "coinbase",
        "paypal",
        "plaid",
        "robinhood",
        "square",
        "stripe",
        "venmo",
    }
)

LOCATION_GROUPS: dict[str, tuple[str, ...]] = {
    "austin": ("austin",),
    "bengaluru": ("bengaluru", "bangalore", "blr"),
    "boston": ("boston",),
    "chicago": ("chicago",),
    "denver": ("denver",),
    "dubai": ("dubai",),
    "lisbon": ("lisbon",),
    "london": ("london",),
    "mountain view": ("mountain view",),
    "new york": ("new york", "nyc", "new york city"),
    "san francisco": ("san francisco", "sf", "san fran", "bay area"),
    "san jose": ("san jose",),
    "seattle": ("seattle",),
    "tokyo": ("tokyo",),
}

FOUNDER_TERMS = ("founder", "co founder", "cofounder", "entrepreneur")
MARKETING_TERMS = ("marketing", "growth marketing", "demand generation", "product marketing")
ML_TERMS = ("machine learning", "deep learning", "artificial intelligence", "generative ai")
CV_TERMS = ("computer vision", "vision ai", "image processing")
MENTOR_TERMS = ("mentor", "advisor", "angel investor", "startup advisor")
STARTUP_TERMS = ("startup", "startups", "angel investor")
FUNDRAISING_TERMS = ("fundraising", "raise funding", "raised funding", "angel investor")

SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "ml": ("machine learning", "artificial intelligence"),
    "machine learning": ("machine learning", "artificial intelligence"),
    "deep learning": ("machine learning", "artificial intelligence"),
    "ai": ("artificial intelligence", "machine learning"),
    "artificial intelligence": ("artificial intelligence", "machine learning"),
    "vison": ("computer vision",),
    "vision": ("computer vision",),
    "computer vision": ("computer vision",),
    "fintech": ("fintech",),
    "marketing": ("marketing",),
}

ROLE_ALIASES = {
    "founder": "founder",
    "founders": "founder",
    "co founder": "founder",
    "cofounder": "founder",
}

INTENT_ALIASES: dict[str, tuple[str, ...]] = {
    "mentor": ("mentor", "advisor"),
    "mentorship": ("mentor", "advisor"),
    "advisor": ("mentor", "advisor"),
    "advisors": ("mentor", "advisor"),
    "startup": ("startup",),
    "startups": ("startup",),
    "fundraising": ("fundraising",),
}

SKILL_GROUPS: dict[str, frozenset[str]] = {
    "machine learning": frozenset({"machine learning", "artificial intelligence", "deep learning"}),
    "computer vision": frozenset({"computer vision"}),
    "fintech": frozenset({"fintech"}),
    "marketing": frozenset({"marketing"}),
}

INTENT_GROUPS: dict[str, frozenset[str]] = {
    "mentor": frozenset({"mentor", "advisor"}),
    "startup": frozenset({"startup"}),
    "fundraising": frozenset({"fundraising"}),
}

COMPANY_ALIASES = {
    "google": "google",
    "google brain": "google",
    "google research": "google",
    "alphabet": "google",
    "stripe": "stripe",
}


def derive_location_terms(location: str) -> frozenset[str]:
    text = normalize_text(location)
    terms = set(tokenize(text))
    for aliases in LOCATION_GROUPS.values():
        if any(contains_term(text, alias) for alias in aliases):
            terms.update(aliases)
    return frozenset(term for term in terms if term)


def derive_tags(text: str, companies: Iterable[str]) -> frozenset[str]:
    normalized = normalize_text(text)
    tokens = set(tokenize(normalized))
    tags: set[str] = set()

    if contains_phrase(normalized, FOUNDER_TERMS):
        tags.update({"founder", "startup"})
    if contains_phrase(normalized, MARKETING_TERMS):
        tags.add("marketing")

    company_names = {normalize_text(company) for company in companies if company}
    if "fintech" in tokens or company_names.intersection(FINTECH_COMPANIES):
        tags.add("fintech")
    if contains_phrase(normalized, ML_TERMS) or "ml" in tokens or "ai" in tokens:
        tags.update({"machine learning", "artificial intelligence"})
    if contains_phrase(normalized, CV_TERMS):
        tags.add("computer vision")
    if contains_phrase(normalized, MENTOR_TERMS):
        tags.update({"mentor", "advisor"})
    if contains_phrase(normalized, STARTUP_TERMS):
        tags.add("startup")
    if contains_phrase(normalized, FUNDRAISING_TERMS):
        tags.add("fundraising")
    return frozenset(tags)


def canonical_company(name: str) -> str:
    normalized = normalize_text(name)
    return COMPANY_ALIASES.get(normalized, normalized)


def company_vocabulary(names: Iterable[str]) -> tuple[str, ...]:
    vocabulary: list[str] = []
    seen: set[str] = set()
    for name in names:
        normalized = canonical_company(name)
        if len(normalized) < 3 or normalized in STOPWORDS or normalized in GENERIC_COMPANIES:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        vocabulary.append(normalized)
    return tuple(vocabulary)


def parse_query(query: str, company_names: Iterable[str] = ()) -> ParsedQuery:
    """Extract facets and build the text that is actually embedded.

    Recognized aliases become canonical facets. Words the vocabulary does not
    cover stay in the expanded string, which is what the dense encoder sees.
    """

    normalized = normalize_text(query)
    expansions: list[str] = [query]
    locations: set[str] = set()
    companies: set[str] = set()
    roles: set[str] = set()
    skills: set[str] = set()
    intents: set[str] = set()

    for canonical, aliases in LOCATION_GROUPS.items():
        if any(contains_term(normalized, alias) for alias in aliases):
            locations.add(canonical)
            expansions.append(canonical)

    phrases = set(COMPANY_ALIASES) | set(company_vocabulary(company_names))
    for phrase in sorted(phrases, key=len, reverse=True):
        if contains_term(normalized, phrase):
            canonical = canonical_company(phrase)
            companies.add(canonical)
            expansions.append(canonical)

    for alias, canonical in ROLE_ALIASES.items():
        if contains_term(normalized, alias):
            roles.add(canonical)
            expansions.append(canonical)

    for alias, values in _longest_first(SKILL_ALIASES):
        if contains_term(normalized, alias):
            skills.update(values)
            expansions.extend(values)

    for alias, values in _longest_first(INTENT_ALIASES):
        if contains_term(normalized, alias):
            intents.update(values)
            expansions.extend(values)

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


def _longest_first(aliases: dict[str, tuple[str, ...]]) -> list[tuple[str, tuple[str, ...]]]:
    return sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True)
