from __future__ import annotations

from roster.facets import parse_query
from roster.features import (
    company_in_employment_context,
    company_name_matches,
    feature_hits,
    feature_weight,
    location_matches,
)
from tests.helpers import make_actor


def test_company_name_match_requires_a_token_boundary() -> None:
    assert company_name_matches("meta", "Meta Platforms")
    assert not company_name_matches("meta", "Metallic Design")
    assert company_name_matches("google", "Google Research")


def test_bay_area_profile_matches_a_san_francisco_constraint() -> None:
    actor = make_actor(
        location_raw="San Francisco Bay Area, California",
        location_terms=frozenset({"san francisco", "sf", "bay area", "san fran"}),
    )

    assert location_matches("san francisco", actor)


def test_employment_context_catches_ex_company_in_a_title() -> None:
    actor = make_actor(headline="Staff software engineer | Ex-Google | Seattle", current_company="Cedarline")
    parsed = parse_query("Show me people who worked at Google")

    keys = [hit.key for hit in feature_hits(parsed, actor)]
    assert "company:google" in keys


def test_multi_word_company_matches_in_an_employment_phrase() -> None:
    assert company_in_employment_context("northwind health", "Staff engineer | Ex-Northwind Health")
    actor = make_actor(headline="Staff engineer | Ex-Northwind Health", current_company="Cedarline")
    parsed = parse_query("people who worked at Northwind Health", company_names=["Northwind Health"])

    assert "company:northwind health" in [hit.key for hit in feature_hits(parsed, actor)]


def test_employment_context_rejects_a_company_token_inside_a_longer_word() -> None:
    assert not company_in_employment_context("meta", "Designer at Metallic Studio")
    actor = make_actor(headline="Designer at Metallic Studio", current_company="Metallic Studio")
    parsed = parse_query("people who worked at Meta", company_names=["Meta"])

    assert feature_weight(parsed, actor) == 0.0


def test_bio_mention_without_employment_does_not_count_as_a_company_match() -> None:
    actor = make_actor(
        headline="Operations consultant | Austin",
        bio="Wrote a case note about Google hiring memos.",
        current_company="Blake Advisory",
        work_companies=("Blake Advisory",),
        work_titles=("Operations Consultant",),
        work_descriptions=("Advises operations teams on staffing plans.",),
    )
    parsed = parse_query("Show me people who worked at Google")

    assert feature_weight(parsed, actor) == 0.0


def test_completeness_requires_every_requested_skill_and_intent_group() -> None:
    parsed = parse_query("someone who can mentor me for my startup for vison stuff")
    full = make_actor(derived_tags=frozenset({"computer vision", "mentor", "startup"}))
    partial = make_actor(derived_tags=frozenset({"computer vision"}))

    assert feature_weight(parsed, full) > feature_weight(parsed, partial)
    assert "completeness:skill+intent" in [hit.key for hit in feature_hits(parsed, full)]
    assert "completeness:skill+intent" not in [hit.key for hit in feature_hits(parsed, partial)]


def test_founder_in_another_city_misses_the_location_feature() -> None:
    parsed = parse_query("Find founders in San Francisco")
    local = make_actor(
        derived_tags=frozenset({"founder", "startup"}),
        location_terms=frozenset({"san francisco", "sf", "bay area"}),
    )
    remote = make_actor(
        derived_tags=frozenset({"founder", "startup"}),
        location_terms=frozenset({"bengaluru", "bangalore", "blr"}),
    )

    assert feature_weight(parsed, local) > feature_weight(parsed, remote)
    assert any(hit.key == "role:founder" for hit in feature_hits(parsed, local))
    assert any(hit.key == "location:san francisco" for hit in feature_hits(parsed, local))
