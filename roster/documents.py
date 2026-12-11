"""Build one searchable document per person."""

from __future__ import annotations

from .facets import derive_location_terms, derive_tags
from .models import ActorDocument
from .text import clean_text, normalize_text, unique_preserving_order


def derive_actor_id(raw_actor: dict, index: int = 0) -> str:
    identities = raw_actor.get("platform_identities") or []
    primary = next((item for item in identities if item.get("is_primary")), None)
    chosen = primary or (identities[0] if identities else {})
    platform = normalize_text(chosen.get("platform")) or "actor"
    platform_id = normalize_text(chosen.get("platform_id")).replace(" ", "-")
    if platform_id:
        return f"{platform}:{platform_id}"
    name = normalize_text((raw_actor.get("profile") or {}).get("name")).replace(" ", "-")
    return f"fallback:{name or index}"


def build_actor_document(raw_actor: dict, index: int = 0) -> ActorDocument:
    profile = raw_actor.get("profile") or {}
    professional = raw_actor.get("professional") or {}
    current = professional.get("current_position") or {}
    work_items = professional.get("work_experience") or []
    education_items = professional.get("education") or []

    name = clean_text(profile.get("name"))
    headline = clean_text(profile.get("headline"))
    bio = clean_text(profile.get("bio"))
    location = clean_text(profile.get("location"))
    current_title = clean_text(current.get("title"))
    current_company = clean_text(current.get("company"))

    work_companies = unique_preserving_order(
        item.get("company_name_normalized") or item.get("company_name") or "" for item in work_items
    )
    work_titles = unique_preserving_order(item.get("title") or "" for item in work_items)
    work_descriptions = unique_preserving_order(item.get("description") or "" for item in work_items)
    work_locations = unique_preserving_order(item.get("location") or "" for item in work_items)
    education = unique_preserving_order(_education_line(item) for item in education_items)

    companies = unique_preserving_order((current_company, *work_companies))
    full_parts = [
        name,
        headline,
        bio,
        location,
        current_title,
        current_company,
        " ".join(work_companies),
        " ".join(work_titles),
        " ".join(work_descriptions),
        " ".join(work_locations),
        " ".join(education),
    ]
    full_text = " ".join(part for part in full_parts if part)
    location_terms = derive_location_terms(location)
    tags = derive_tags(full_text, companies)
    search_text = build_search_text(full_text, tags, location_terms)

    return ActorDocument(
        actor_id=derive_actor_id(raw_actor, index),
        name=name,
        headline=headline,
        bio=bio,
        location_raw=location,
        location_terms=location_terms,
        current_title=current_title,
        current_company=current_company,
        work_companies=work_companies,
        work_titles=work_titles,
        work_descriptions=work_descriptions,
        education=education,
        derived_tags=tags,
        search_text=search_text,
    )


def build_search_text(full_text: str, tags: frozenset[str] | set[str], location_terms: frozenset[str]) -> str:
    """Indexed text: the profile, canonical tags, and location aliases.

    Aliases are part of the document so a query for "bengaluru" can match a
    profile whose city field says "Bangalore" before any embedding model sees it.
    """

    parts = [full_text, " ".join(sorted(tags)), " ".join(sorted(location_terms))]
    return " ".join(part for part in parts if part).strip()


def _education_line(item: dict) -> str:
    return " ".join(
        clean_text(part)
        for part in (
            item.get("school"),
            item.get("degree"),
            item.get("field_of_study"),
            item.get("activities"),
        )
        if part
    )
