"""Shared constructors for retrieval tests."""

from __future__ import annotations

from roster.models import ActorDocument


def make_actor(**overrides: object) -> ActorDocument:
    payload: dict[str, object] = {
        "actor_id": "directory:example",
        "name": "Example Person",
        "headline": "",
        "bio": "",
        "location_raw": "",
        "location_terms": frozenset(),
        "current_title": "",
        "current_company": "",
        "work_companies": (),
        "work_titles": (),
        "work_descriptions": (),
        "education": (),
        "derived_tags": frozenset(),
        "search_text": "",
    }
    payload.update(overrides)
    return ActorDocument(**payload)  # type: ignore[arg-type]
