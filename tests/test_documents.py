from __future__ import annotations

from roster.documents import build_actor_document, derive_actor_id


def test_actor_id_uses_the_primary_platform_identity() -> None:
    raw_actor = {
        "platform_identities": [
            {"platform": "directory", "platform_id": "primary-id", "is_primary": True},
            {"platform": "directory", "platform_id": "other-id", "is_primary": False},
        ],
        "profile": {"name": "Example Person"},
    }

    assert derive_actor_id(raw_actor) == "directory:primary-id"


def test_actor_id_falls_back_to_the_name() -> None:
    document = build_actor_document({"profile": {"name": "Pat Lee"}})

    assert document.actor_id == "fallback:pat-lee"
    assert document.name == "Pat Lee"
    assert document.derived_tags == frozenset()


def test_indexed_text_includes_profile_work_tags_and_location_aliases() -> None:
    document = build_actor_document(
        {
            "platform_identities": [
                {"platform": "directory", "platform_id": "ada-example", "is_primary": True}
            ],
            "profile": {
                "name": "Ada Example",
                "headline": "Machine learning engineer",
                "bio": "Builds forecasting models.",
                "location": "Bangalore, Karnataka, India",
            },
            "professional": {
                "current_position": {"title": "Machine Learning Engineer", "company": "RetailLoop"},
                "work_experience": [
                    {
                        "title": "Machine Learning Engineer",
                        "company_name": "RetailLoop",
                        "description": "Forecasts retail demand.",
                        "location": "Bangalore, Karnataka, India",
                    }
                ],
                "education": [
                    {"school": "Example University", "degree": "BTech", "field_of_study": "Statistics"}
                ],
            },
        }
    )

    assert document.actor_id == "directory:ada-example"
    assert "Ada Example" in document.search_text
    assert "RetailLoop" in document.search_text
    assert "Example University" in document.search_text
    assert "machine learning" in document.search_text
    assert "bengaluru" in document.search_text
    assert "blr" in document.location_terms
