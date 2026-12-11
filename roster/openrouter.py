"""Minimal OpenRouter embeddings client.

The client is optional. The default embedder never constructs it, so the
directory can be searched without an API key.
"""

from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
ASYMMETRIC_MODEL_PREFIXES = ("cohere/", "voyage/", "nvidia/", "intfloat/")


class EmbeddingError(RuntimeError):
    pass


class OpenRouterError(EmbeddingError):
    pass


@dataclass(frozen=True)
class OpenRouterConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    app_name: str = "roster"
    send_input_type: str = "auto"

    @classmethod
    def from_env(cls) -> OpenRouterConfig:
        load_dotenv(Path.cwd() / ".env")
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise OpenRouterError(
                "OPENROUTER_API_KEY is required when --embedder openrouter is selected. "
                "Add it to a .env file in the working directory or export it in the shell."
            )
        return cls(
            api_key=api_key,
            base_url=_setting("OPENROUTER_BASE_URL", DEFAULT_BASE_URL),
            embedding_model=_setting("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            app_name=_setting("OPENROUTER_APP_NAME", "roster"),
            send_input_type=_setting("OPENROUTER_SEND_INPUT_TYPE", "auto").lower(),
        )


class OpenRouterClient:
    def __init__(self, config: OpenRouterConfig | None = None) -> None:
        self.config = config or OpenRouterConfig.from_env()

    def embeddings(
        self,
        input_texts: list[str],
        model: str | None = None,
        dimensions: int | None = None,
        input_type: str | None = None,
    ) -> list[list[float]]:
        model_name = model or self.config.embedding_model
        payload: dict[str, Any] = {
            "input": input_texts,
            "model": model_name,
        }
        if dimensions is not None:
            payload["dimensions"] = dimensions
        if input_type is not None and should_send_input_type(model_name, self.config.send_input_type):
            payload["input_type"] = input_type
        response = self._request_json("/embeddings", payload)
        data = response.get("data") or []
        try:
            vectors = [list(map(float, item["embedding"])) for item in data]
        except (KeyError, TypeError, ValueError) as exc:
            raise OpenRouterError("OpenRouter embeddings response did not include numeric vectors.") from exc
        validate_embedding_count(input_texts, vectors, payload["model"])
        return vectors

    def _request_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.config.base_url.rstrip('/')}{path}",
            data=body,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost",
                "X-Title": self.config.app_name,
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=60) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OpenRouterError(f"OpenRouter request failed with HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise OpenRouterError(f"OpenRouter request failed: {exc.reason}") from exc
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OpenRouterError("OpenRouter returned invalid JSON.") from exc
        if not isinstance(parsed, dict):
            raise OpenRouterError("OpenRouter returned a response that is not a JSON object.")
        return parsed


def should_send_input_type(model_name: str, mode: str) -> bool:
    """Send input_type for asymmetric encoders, or when the caller forces it.

    OpenAI-compatible embedding endpoints can reject an unknown input_type field.
    auto therefore sends the field only for providers that encode queries and
    documents with different models.
    """

    choice = mode.strip().lower()
    if choice == "true":
        return True
    if choice == "false":
        return False
    if choice != "auto":
        raise OpenRouterError(f"OPENROUTER_SEND_INPUT_TYPE must be auto, true, or false. Got {mode!r}.")
    return model_name.strip().lower().startswith(ASYMMETRIC_MODEL_PREFIXES)


def validate_embedding_count(texts: list[str], vectors: list[list[float]], model_name: str) -> None:
    if len(vectors) != len(texts):
        raise EmbeddingError(
            f"Embedding model {model_name} returned {len(vectors)} vectors for {len(texts)} input texts."
        )
    if not vectors:
        return
    width = len(vectors[0])
    if width == 0 or any(len(vector) != width for vector in vectors):
        raise EmbeddingError(f"Embedding model {model_name} returned vectors with inconsistent dimensions.")


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = parse_env_value(value.strip())


def parse_env_value(value: str) -> str:
    if not value:
        return ""
    try:
        parsed = shlex.split(value, comments=False, posix=True)
    except ValueError:
        return value.strip("'\"")
    if len(parsed) == 1:
        return parsed[0]
    return value.strip("'\"")


def _setting(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    return value or default
