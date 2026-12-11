"""Text normalization shared by indexing and query parsing."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an the of to and or in on for with from at by as is are was were be been being
    who whom whose what which that this these those me my our your their i you we
    someone somebody people person find show looking look want need can could would
    good great stuff things thing into over under about than then has have had
    """.split()
)

GENERIC_COMPANIES = frozenset(
    {
        "independent",
        "self employed",
        "freelance",
        "student",
        "various",
        "na",
        "none",
        "stealth",
        "consultant",
    }
)


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(value: object) -> str:
    text = clean_text(value).lower().replace("-", " ").replace("/", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(value: object) -> list[str]:
    return TOKEN_RE.findall(normalize_text(value))


def content_tokens(value: object) -> list[str]:
    return [token for token in tokenize(value) if token not in STOPWORDS and len(token) > 1]


def contains_phrase(text: str, phrases: Iterable[str]) -> bool:
    haystack = f" {normalize_text(text)} "
    return any(f" {normalize_text(phrase)} " in haystack for phrase in phrases)


def contains_term(text: str, term: str) -> bool:
    normalized_text = normalize_text(text)
    normalized_term = normalize_text(term)
    if not normalized_term:
        return False
    if " " in normalized_term:
        return f" {normalized_term} " in f" {normalized_text} "
    return re.search(rf"\b{re.escape(normalized_term)}\b", normalized_text) is not None


def unique_preserving_order(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in values:
        value = clean_text(raw)
        key = normalize_text(value)
        if value and key not in seen:
            seen.add(key)
            ordered.append(value)
    return tuple(ordered)
