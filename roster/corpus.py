"""Load a directory export and a query list from local files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .documents import build_actor_document
from .models import ActorDocument


def load_actor_documents(path: str | Path) -> list[ActorDocument]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Profile file not found: {file_path}")
    try:
        raw_actors = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {file_path}: {exc}") from exc
    if not isinstance(raw_actors, list):
        raise ValueError(f"Profile file must contain a JSON list: {file_path}")
    return [build_actor_document(actor, index) for index, actor in enumerate(raw_actors)]


def load_queries(path: str | Path) -> list[str]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Query file not found: {file_path}")
    with file_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return []
        query_field = "queries" if "queries" in reader.fieldnames else reader.fieldnames[0]
        return [row[query_field].strip() for row in reader if row.get(query_field, "").strip()]


def write_json(path: str | Path, payload: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
