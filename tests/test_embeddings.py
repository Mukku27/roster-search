from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from roster.embeddings import HashingEmbedder, get_embedder, load_or_create_embeddings
from roster.openrouter import (
    OpenRouterClient,
    OpenRouterConfig,
    OpenRouterError,
    load_dotenv,
    parse_env_value,
    should_send_input_type,
)
from roster.ranker import cosine_similarity


def test_hashing_embedder_is_deterministic_and_unit_length() -> None:
    embedder = HashingEmbedder()
    first = embedder.encode(["machine learning engineer in Bengaluru"], input_type="search_document")[0]
    second = embedder.encode(["machine learning engineer in Bengaluru"], input_type="search_query")[0]

    assert first == second
    assert len(first) == 256
    assert cosine_similarity(first, first) == pytest.approx(1.0)
    assert embedder.name == "hashing-v1-256"


def test_hashing_embedder_separates_unrelated_text() -> None:
    embedder = HashingEmbedder()
    related, unrelated = embedder.encode(
        [
            "machine learning engineer bengaluru forecasting models",
            "hardware motor controllers tokyo factory",
        ]
    )

    assert cosine_similarity(related, related) > cosine_similarity(related, unrelated)


def test_default_embedder_does_not_require_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ROSTER_EMBEDDER", raising=False)

    embedder = get_embedder()

    assert embedder.name.startswith("hashing-v1")
    assert embedder.encode(["directory"])[0]


def test_embedding_cache_reuses_vectors_and_rebuilds_a_corrupt_file(tmp_path: Path) -> None:
    class CountingEmbedder:
        name = "counting"

        def __init__(self) -> None:
            self.calls = 0

        def encode(self, texts: list[str], *, input_type: str = "search_document") -> list[list[float]]:
            del input_type
            self.calls += 1
            return [[float(len(text)), 1.0] for text in texts]

    embedder = CountingEmbedder()
    texts = ["alpha", "beta"]
    first = load_or_create_embeddings(texts, embedder, tmp_path)
    second = load_or_create_embeddings(texts, embedder, tmp_path)
    assert first == second
    assert embedder.calls == 1

    cache_file = next(tmp_path.glob("*.json"))
    cache_file.write_text(json.dumps([[1.0]]), encoding="utf-8")
    third = load_or_create_embeddings(texts, embedder, tmp_path)
    assert third == first
    assert embedder.calls == 2


def test_dotenv_loader_supports_quoted_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_EMBEDDING_MODEL", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "OPENROUTER_API_KEY='test-key'",
                'OPENROUTER_EMBEDDING_MODEL="openai/text-embedding-3-small"',
            ]
        ),
        encoding="utf-8",
    )

    load_dotenv(env_path)

    assert parse_env_value('"quoted"') == "quoted"
    monkeypatch.chdir(tmp_path)
    config = OpenRouterConfig.from_env()
    assert config.api_key == "test-key"
    assert config.embedding_model == "openai/text-embedding-3-small"


def test_openrouter_config_requires_an_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        OpenRouterConfig.from_env()


def test_openrouter_client_parses_embedding_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def read(self) -> bytes:
            return json.dumps({"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]}).encode()

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def fake_urlopen(request: Any, timeout: int = 0) -> FakeResponse:
        del timeout
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode())
        captured["authorization"] = request.get_header("Authorization")
        return FakeResponse()

    monkeypatch.setattr("roster.openrouter.urlopen", fake_urlopen)
    client = OpenRouterClient(
        OpenRouterConfig(
            api_key="test-key",
            embedding_model="openai/text-embedding-3-small",
            send_input_type="true",
        )
    )

    vectors = client.embeddings(["query text", "document text"], input_type="search_query")

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["input_type"] == "search_query"
    assert captured["authorization"] == "Bearer test-key"
    assert str(captured["url"]).endswith("/embeddings")


def test_openrouter_omits_input_type_for_openai_models_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_embedding_request(monkeypatch)
    client = OpenRouterClient(
        OpenRouterConfig(api_key="test-key", embedding_model="openai/text-embedding-3-small")
    )

    client.embeddings(["query text"], input_type="search_query")

    assert "input_type" not in captured["body"]


def test_openrouter_sends_input_type_for_asymmetric_encoders(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_embedding_request(monkeypatch)
    client = OpenRouterClient(OpenRouterConfig(api_key="test-key", embedding_model="cohere/embed-english-v3.0"))

    client.embeddings(["query text"], input_type="search_query")

    assert captured["body"]["input_type"] == "search_query"


def test_openrouter_send_input_type_can_be_forced_on_or_off(monkeypatch: pytest.MonkeyPatch) -> None:
    forced_on = _capture_embedding_request(monkeypatch)
    OpenRouterClient(
        OpenRouterConfig(api_key="test-key", embedding_model="openai/text-embedding-3-small", send_input_type="true")
    ).embeddings(["query text"], input_type="search_document")
    assert forced_on["body"]["input_type"] == "search_document"

    forced_off = _capture_embedding_request(monkeypatch)
    OpenRouterClient(
        OpenRouterConfig(api_key="test-key", embedding_model="cohere/embed-english-v3.0", send_input_type="false")
    ).embeddings(["document text"], input_type="search_document")
    assert "input_type" not in forced_off["body"]


def test_openrouter_send_input_type_rejects_an_unknown_mode() -> None:
    with pytest.raises(OpenRouterError, match="OPENROUTER_SEND_INPUT_TYPE"):
        should_send_input_type("openai/text-embedding-3-small", "sometimes")


def test_openrouter_send_input_type_is_read_from_the_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_SEND_INPUT_TYPE", "false")

    config = OpenRouterConfig.from_env()

    assert config.send_input_type == "false"


def _capture_embedding_request(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    class FakeResponse:
        def read(self) -> bytes:
            return json.dumps({"data": [{"embedding": [0.1, 0.2]}]}).encode()

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def fake_urlopen(request: Any, timeout: int = 0) -> FakeResponse:
        del timeout
        captured["body"] = json.loads(request.data.decode())
        return FakeResponse()

    monkeypatch.setattr("roster.openrouter.urlopen", fake_urlopen)
    return captured
