from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import ActorDocument
from .normalization import SearchRepresentation, build_actor_document


def load_actor_documents(path: str | Path, representation: SearchRepresentation = "full") -> list[ActorDocument]:
    with Path(path).open(encoding="utf-8") as handle:
        raw_actors = json.load(handle)
    return [build_actor_document(actor, index, representation=representation) for index, actor in enumerate(raw_actors)]


def load_queries(path: str | Path) -> list[str]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return []
        query_field = "queries" if "queries" in reader.fieldnames else reader.fieldnames[0]
        return [row[query_field].strip() for row in reader if row.get(query_field, "").strip()]
