from __future__ import annotations

import json
from pathlib import Path

import pytest

from roster.embeddings import HashingEmbedder, get_embedder, load_or_create_embeddings
from roster.openrouter import OpenRouterClient, OpenRouterConfig, OpenRouterError, load_dotenv, parse_env_value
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

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    def fake_urlopen(request, timeout=0):  # type: ignore[no-untyped-def]
        del timeout
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode())
        captured["authorization"] = request.get_header("Authorization")
        return FakeResponse()

    monkeypatch.setattr("roster.openrouter.urlopen", fake_urlopen)
    client = OpenRouterClient(
        OpenRouterConfig(api_key="test-key", embedding_model="openai/text-embedding-3-small")
    )

    vectors = client.embeddings(["query text", "document text"], input_type="search_query")

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert captured["body"]["input_type"] == "search_query"
    assert captured["authorization"] == "Bearer test-key"
    assert str(captured["url"]).endswith("/embeddings")
