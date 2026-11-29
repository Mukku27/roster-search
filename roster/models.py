"""Value types for directory documents, parsed queries, and ranked hits."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ActorDocument:
    actor_id: str
    name: str
    headline: str
    bio: str
    location_raw: str
    location_terms: frozenset[str]
    current_title: str
    current_company: str
    work_companies: tuple[str, ...]
    work_titles: tuple[str, ...]
    work_descriptions: tuple[str, ...]
    education: tuple[str, ...]
    derived_tags: frozenset[str]
    search_text: str


@dataclass(frozen=True)
class ParsedQuery:
    original: str
    expanded: str
    locations: frozenset[str] = field(default_factory=frozenset)
    companies: frozenset[str] = field(default_factory=frozenset)
    roles: frozenset[str] = field(default_factory=frozenset)
    skills: frozenset[str] = field(default_factory=frozenset)
    intents: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class FeatureHit:
    key: str
    weight: float


@dataclass(frozen=True)
class RankedResult:
    actor: ActorDocument
    score: float
    dense_score: float
    lexical_score: float
    evidence: tuple[str, ...]
