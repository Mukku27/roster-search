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
DEFAULT_RETRIEVAL_MODEL = "openai/gpt-4o-mini"
REPO_ROOT = Path(__file__).resolve().parents[1]


class OpenRouterError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpenRouterConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    retrieval_model: str = DEFAULT_RETRIEVAL_MODEL
    app_name: str = "brace-task"

    @classmethod
    def from_env(cls) -> "OpenRouterConfig":
        load_dotenv(REPO_ROOT / ".env")
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise OpenRouterError(
                "OPENROUTER_API_KEY is required for OpenRouter-backed retrieval. "
                "Add it to /Users/mukku27/Desktop/brace/task/.env or export it in your shell."
            )
        return cls(
            api_key=api_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
            embedding_model=os.getenv("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
            or DEFAULT_EMBEDDING_MODEL,
            retrieval_model=os.getenv("OPENROUTER_RETRIEVAL_MODEL", DEFAULT_RETRIEVAL_MODEL).strip()
            or DEFAULT_RETRIEVAL_MODEL,
            app_name=os.getenv("OPENROUTER_APP_NAME", "brace-task").strip() or "brace-task",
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
        payload: dict[str, Any] = {"input": input_texts if len(input_texts) > 1 else input_texts[0]}
        payload["model"] = model or self.config.embedding_model
        if dimensions is not None:
            payload["dimensions"] = dimensions
        if input_type is not None:
            payload["input_type"] = input_type
        response = self._request_json("/embeddings", payload)
        data = response.get("data") or []
        return [list(map(float, item["embedding"])) for item in data]

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
        response_format: dict[str, str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "messages": messages,
            "model": model or self.config.retrieval_model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        response = self._request_json("/chat/completions", payload)
        choices = response.get("choices") or []
        if not choices:
            raise OpenRouterError("OpenRouter chat completion returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise OpenRouterError("OpenRouter chat completion returned an empty message.")
        return content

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
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OpenRouterError("OpenRouter returned invalid JSON.") from exc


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
