from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Protocol

from .openrouter import OpenRouterClient, OpenRouterError


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> list[list[float]]:
        ...


class OpenRouterEmbedder:
    def __init__(self, client: OpenRouterClient | None = None, model_name: str | None = None) -> None:
        self.client = client or OpenRouterClient()
        self.model_name = model_name or self.client.config.embedding_model
        self.name = self.model_name

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.client.embeddings(texts, model=self.model_name, input_type="search_document")
        validate_embedding_count(texts, vectors, self.model_name)
        return vectors


def get_embedder() -> Embedder:
    return OpenRouterEmbedder()


def cache_key(texts: list[str], model_name: str) -> str:
    payload = json.dumps({"model": model_name, "texts": texts}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def load_or_create_embeddings(texts: list[str], embedder: Embedder, cache_dir: str | Path) -> list[list[float]]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    path = cache_path / f"{cache_key(texts, embedder.name)}.json"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            vectors = json.load(handle)
        if len(vectors) == len(texts):
            return vectors
        path.unlink()
    vectors = embedder.encode(texts)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(vectors, handle)
    return vectors


def validate_embedding_count(texts: list[str], vectors: list[list[float]], model_name: str) -> None:
    if len(vectors) != len(texts):
        raise OpenRouterError(
            f"Embedding model {model_name} returned {len(vectors)} vectors for {len(texts)} input texts."
        )
