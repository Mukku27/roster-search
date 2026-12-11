from __future__ import annotations

import json
from pathlib import Path

import pytest

from roster.cli import main


def test_run_writes_ranked_json_without_an_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ROSTER_EMBEDDER", raising=False)
    output = tmp_path / "results.json"
    debug = tmp_path / "debug.json"

    main(
        [
            "run",
            "--profiles",
            "data/profiles.json",
            "--queries",
            "data/queries.csv",
            "--output",
            str(output),
            "--debug-output",
            str(debug),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--top-k",
            "5",
            "--embedder",
            "hashing",
        ]
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    debug_payload = json.loads(debug.read_text(encoding="utf-8"))
    assert len(payload) == 8
    for item in payload:
        assert item["embedder"] == "hashing-v1-256"
        scores = [result["score"] for result in item["results"]]
        assert scores == sorted(scores, reverse=True)
        assert len(item["results"]) == 5
        for result in item["results"]:
            assert set(result) == {"actor_id", "score", "evidence"}
            assert result["actor_id"].startswith("directory:")
            assert result["evidence"][0].startswith("dense:")
    assert debug_payload[0]["embedder"] == "hashing-v1-256"
    assert "name" in debug_payload[0]["results"][0]


def test_search_prints_one_query(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    main(
        [
            "search",
            "Find founders in San Francisco",
            "--top-k",
            "2",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--embedder",
            "hashing",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "Find founders in San Francisco"
    assert len(payload["results"]) == 2


def test_missing_profile_file_exits_with_status_2(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "search",
                "founders",
                "--profiles",
                str(tmp_path / "missing.json"),
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )

    assert exc.value.code == 2


def test_search_uses_the_packaged_directory_outside_the_working_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ROSTER_EMBEDDER", raising=False)
    monkeypatch.chdir(tmp_path)

    main(
        [
            "search",
            "Find founders in San Francisco",
            "--top-k",
            "2",
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "Find founders in San Francisco"
    assert len(payload["results"]) == 2
    assert payload["results"][0]["actor_id"].startswith("directory:")


def test_search_prefers_data_in_the_working_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    profile = {
        "platform_identities": [{"platform": "directory", "platform_id": "local-only", "is_primary": True}],
        "profile": {
            "name": "Local Only",
            "headline": "Founder in San Francisco",
            "location": "San Francisco, California, United States",
        },
    }
    (data_dir / "profiles.json").write_text(json.dumps([profile]), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    main(
        [
            "search",
            "Find founders in San Francisco",
            "--top-k",
            "1",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--embedder",
            "hashing",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["results"][0]["actor_id"] == "directory:local-only"
