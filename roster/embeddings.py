"""Embedding providers and a content-addressed vector cache.

`HashingEmbedder` is the default. It is deterministic, has no network
dependency, and is enough to exercise ranking in tests and local demos.
`OpenRouterEmbedder` is the semantic provider: query text and document text
are encoded with different input types when the model supports that distinction.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Protocol

from .openrouter import OpenRouterClient, validate_embedding_count
from .text import tokenize


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], *, input_type: str = "search_document") -> list[list[float]]:
        ...


class HashingEmbedder:
    """Signed feature hashing over tokens and adjacent token pairs."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 8:
            raise ValueError("Hashing embedder dimensions must be at least 8.")
        self.dimensions = dimensions
        self.name = f"hashing-v1-{dimensions}"

    def encode(self, texts: list[str], *, input_type: str = "search_document") -> list[list[float]]:
        del input_type
        return [_hash_text(text, self.dimensions) for text in texts]


class OpenRouterEmbedder:
    def __init__(self, client: OpenRouterClient | None = None, model_name: str | None = None) -> None:
        self.client = client or OpenRouterClient()
        self.model_name = model_name or self.client.config.embedding_model
        self.name = self.model_name

    def encode(self, texts: list[str], *, input_type: str = "search_document") -> list[list[float]]:
        if not texts:
            return []
        vectors = self.client.embeddings(texts, model=self.model_name, input_type=input_type)
        validate_embedding_count(texts, vectors, self.model_name)
        return vectors


def get_embedder(name: str | None = None) -> Embedder:
    choice = (name or os.getenv("ROSTER_EMBEDDER") or "hashing").strip().lower()
    if choice == "hashing":
        return HashingEmbedder()
    if choice == "openrouter":
        return OpenRouterEmbedder()
    raise ValueError(f"Unknown embedder {choice!r}. Expected 'hashing' or 'openrouter'.")


def cache_key(texts: list[str], model_name: str) -> str:
    payload = json.dumps({"model": model_name, "texts": texts}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def load_or_create_embeddings(texts: list[str], embedder: Embedder, cache_dir: str | Path) -> list[list[float]]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    path = cache_path / f"{cache_key(texts, embedder.name)}.json"
    if path.exists():
        try:
            vectors = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            vectors = None
        if _usable_cache(vectors, texts):
            return vectors
        path.unlink()
    vectors = embedder.encode(texts, input_type="search_document")
    validate_embedding_count(texts, vectors, embedder.name)
    path.write_text(json.dumps(vectors), encoding="utf-8")
    return vectors


def _usable_cache(vectors: object, texts: list[str]) -> bool:
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        return False
    if not texts:
        return True
    width = len(vectors[0]) if isinstance(vectors[0], list) else 0
    if width == 0:
        return False
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != width:
            return False
        if any(not isinstance(value, (int, float)) for value in vector):
            return False
    return True


def _hash_text(text: str, dimensions: int) -> list[float]:
    buckets = [0.0] * dimensions
    tokens = tokenize(text)
    features = tokens + [f"{left}_{right}" for left, right in zip(tokens, tokens[1:], strict=False)]
    for feature in features:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        buckets[index] += sign
    norm = math.sqrt(sum(value * value for value in buckets))
    if norm == 0.0:
        return buckets
    return [value / norm for value in buckets]
