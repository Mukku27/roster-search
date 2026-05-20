from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from .models import ActorDocument
from .text_utils import contains_phrase, normalize_text, tokenize, unique_preserving_order


SearchRepresentation = Literal["profile", "full"]

FINTECH_COMPANIES = {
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


def derive_actor_id(raw_actor: dict, index: int = 0) -> str:
    identities = raw_actor.get("platform_identities") or []
    primary = next((item for item in identities if item.get("is_primary")), None)
    chosen = primary or (identities[0] if identities else {})
    platform = normalize_text(chosen.get("platform")) or "actor"
    platform_id = normalize_text(chosen.get("platform_id"))
    if platform_id:
        return f"{platform}:{platform_id}"
    name = normalize_text((raw_actor.get("profile") or {}).get("name")).replace(" ", "-")
    return f"fallback:{name or index}"


def derive_location_terms(location: str) -> frozenset[str]:
    text = normalize_text(location)
    terms: set[str] = set(tokenize(text))
    if "bengaluru" in text or "bangalore" in text:
        terms.update({"bengaluru", "bangalore", "blr"})
    if "san francisco" in text:
        terms.update({"san francisco", "sf", "san fran", "bay area"})
    if "san francisco bay area" in text or text == "san francisco bay area":
        terms.update({"san francisco", "sf", "san fran", "bay area"})
    return frozenset(terms)


def derive_tags(text: str, work_companies: Iterable[str], current_title: str) -> frozenset[str]:
    norm = normalize_text(text)
    tokens = set(tokenize(norm))
    company_tokens = {normalize_text(company) for company in work_companies}
    tags: set[str] = set()

    if contains_phrase(norm, ["founder", "co founder", "cofounder", "entrepreneur"]):
        tags.update({"founder", "startup"})
    if contains_phrase(current_title, ["founder", "co founder", "cofounder"]):
        tags.update({"founder", "startup"})

    if contains_phrase(norm, ["marketing", "growth marketing", "go to market", "brand", "demand generation"]):
        tags.add("marketing")
    if "fintech" in tokens or company_tokens.intersection(FINTECH_COMPANIES):
        tags.add("fintech")

    if contains_phrase(
        norm,
        [
            "machine learning",
            "deep learning",
            "artificial intelligence",
            "data scientist",
            "research scientist",
            "recommendation systems",
            "generative ai",
        ],
    ) or "ml" in tokens or "ai" in tokens:
        tags.update({"machine learning", "artificial intelligence"})

    if contains_phrase(
        norm,
        ["computer vision", "vision ai", "image processing", "autopilot", "biometrics", "vision systems"],
    ):
        tags.add("computer vision")

    if contains_phrase(norm, ["mentor", "advisor", "angel investor", "helping founders", "startup advisor"]):
        tags.update({"mentor", "advisor"})

    if contains_phrase(norm, ["startup", "startups", "yc", "venture", "angel investor"]):
        tags.add("startup")

    if contains_phrase(norm, ["fundraising", "raise funding", "raised funding", "investor"]):
        tags.add("fundraising")

    return frozenset(tags)


def build_actor_document(raw_actor: dict, index: int = 0, representation: SearchRepresentation = "full") -> ActorDocument:
    profile = raw_actor.get("profile") or {}
    professional = raw_actor.get("professional") or {}
    current = professional.get("current_position") or {}
    work_items = professional.get("work_experience") or []
    education_items = professional.get("education") or []

    name = profile.get("name") or ""
    headline = profile.get("headline") or ""
    bio = profile.get("bio") or ""
    location = profile.get("location") or ""
    current_title = current.get("title") or ""
    current_company = current.get("company") or ""

    work_companies = unique_preserving_order(
        (item.get("company_name_normalized") or item.get("company_name") or "") for item in work_items
    )
    work_titles = unique_preserving_order(item.get("title") or "" for item in work_items)
    work_descriptions = unique_preserving_order(item.get("description") or "" for item in work_items)
    work_locations = unique_preserving_order(item.get("location") or "" for item in work_items)
    education = unique_preserving_order(
        " ".join(
            part
            for part in [
                item.get("school") or "",
                item.get("degree") or "",
                item.get("field_of_study") or "",
                item.get("activities") or "",
            ]
            if part
        )
        for item in education_items
    )

    profile_parts = [
        name,
        headline,
        bio,
        location,
    ]
    full_parts = [
        *profile_parts,
        current_title,
        current_company,
        " ".join(work_companies),
        " ".join(work_titles),
        " ".join(work_descriptions),
        " ".join(work_locations),
        " ".join(education),
    ]
    full_text = " ".join(part for part in full_parts if part)
    tags = derive_tags(full_text, work_companies, current_title)
    search_text = build_search_text(profile_parts, full_parts, tags, representation)

    return ActorDocument(
        actor_id=derive_actor_id(raw_actor, index),
        name=str(name or ""),
        headline=str(headline or ""),
        bio=str(bio or ""),
        location_raw=str(location or ""),
        location_terms=derive_location_terms(str(location or "")),
        current_title=str(current_title or ""),
        current_company=str(current_company or ""),
        work_companies=tuple(work_companies),
        work_titles=tuple(work_titles),
        education=tuple(education),
        derived_tags=tags,
        search_text=search_text,
    )


def build_search_text(
    profile_parts: Iterable[object],
    full_parts: Iterable[object],
    tags: Iterable[str],
    representation: SearchRepresentation,
) -> str:
    if representation == "profile":
        return " ".join(str(part) for part in profile_parts if part)
    if representation == "full":
        full_text = " ".join(str(part) for part in full_parts if part)
        return " ".join([full_text, " ".join(sorted(tags))]).strip()
    raise ValueError(f"Unsupported search representation: {representation}")
