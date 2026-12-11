from __future__ import annotations

from roster.facets import derive_location_terms, derive_tags, parse_query
from roster.text import content_tokens, contains_term, normalize_text


def test_hyphenated_words_match_spaced_aliases() -> None:
    assert normalize_text("Co-founder, ex-Google") == "co founder ex google"
    assert contains_term("Co-founder at Lumenfield", "co founder")
    assert "founder" in derive_tags("Co-founder at Lumenfield", [])


def test_location_aliases_include_the_whole_metro_group() -> None:
    terms = derive_location_terms("Bangalore, Karnataka, India")

    assert "bengaluru" in terms
    assert "blr" in terms
    assert "san francisco" not in terms


def test_fintech_tag_comes_from_employer_list_or_the_word() -> None:
    assert "fintech" in derive_tags("Backend engineer", ["Stripe"])
    assert "fintech" not in derive_tags("Marketing director at a retailer", ["Northwind Goods"])
    assert "marketing" in derive_tags("Head of Marketing", [])


def test_query_parser_folds_aliases_and_keeps_unknown_words() -> None:
    parsed = parse_query("someone from blr good with ml and vison stuff")

    assert "bengaluru" in parsed.locations
    assert "machine learning" in parsed.skills
    assert "computer vision" in parsed.skills
    assert "bengaluru" in parsed.expanded
    assert "computer vision" in parsed.expanded
    assert "stuff" in parsed.expanded


def test_query_parser_extracts_role_company_and_intent() -> None:
    parsed = parse_query("founders in sf who worked at Google for mentorship")

    assert parsed.locations == frozenset({"san francisco"})
    assert parsed.companies == frozenset({"google"})
    assert parsed.roles == frozenset({"founder"})
    assert "mentor" in parsed.intents
    assert "advisor" in parsed.intents


def test_google_research_alias_collapses_to_google() -> None:
    parsed = parse_query("people from Google Research")

    assert parsed.companies == frozenset({"google"})


def test_company_vocabulary_matches_employers_from_the_directory() -> None:
    parsed = parse_query("marketing people at Plaid", company_names=["Plaid", "Northwind Goods"])

    assert "plaid" in parsed.companies
    assert "northwind goods" not in parsed.companies


def test_unrecognized_query_stays_intact_for_the_embedder() -> None:
    parsed = parse_query("people building climate hardware communities")

    assert parsed.expanded.startswith("people building climate hardware communities")
    assert not parsed.locations
    assert not parsed.companies
    assert not parsed.skills


def test_content_tokens_drop_query_glue_words() -> None:
    assert content_tokens("Show me people who worked at Google") == ["worked", "google"]
