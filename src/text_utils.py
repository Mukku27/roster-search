from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(value: object) -> str:
    return clean_text(value).lower()


def tokenize(value: object) -> list[str]:
    return TOKEN_RE.findall(normalize_text(value))


def contains_phrase(text: str, phrases: Iterable[str]) -> bool:
    haystack = f" {normalize_text(text)} "
    return any(f" {normalize_text(phrase)} " in haystack for phrase in phrases)


def unique_preserving_order(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        value = clean_text(raw)
        key = value.lower()
        if value and key not in seen:
            seen.add(key)
            out.append(value)
    return tuple(out)


def min_max_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]

