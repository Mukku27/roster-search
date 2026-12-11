from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from roster.cli import main
from roster.corpus import load_actor_documents
from roster.embeddings import HashingEmbedder
from roster.evaluate import (
    constraint_hit_rate,
    evaluate_ablations,
    evaluate_retriever,
    load_labels,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    profiles_matching_constraints,
    recall_at_k,
    satisfies,
)
from roster.ranker import HybridRetriever
from tests.helpers import make_actor

ROOT = Path(__file__).resolve().parents[1]


def test_precision_recall_and_mrr_use_the_cutoff() -> None:
    relevant = {"a", "b", "c", "d"}
    ranked = ["a", "x", "b", "c"]

    assert precision_at_k(relevant, ranked, 3) == pytest.approx(2 / 3)
    assert recall_at_k(relevant, ranked, 3) == pytest.approx(0.5)
    assert mean_reciprocal_rank(relevant, ranked) == pytest.approx(1.0)
    assert mean_reciprocal_rank({"z"}, ranked) == 0.0
    assert recall_at_k(set(), ranked, 3) == 0.0


def test_ndcg_penalizes_a_relevant_hit_below_an_irrelevant_one() -> None:
    perfect = ndcg_at_k({"a", "b"}, ["a", "b", "c"], 3)
    swapped = ndcg_at_k({"a", "b"}, ["c", "a", "b"], 3)
    ideal = 1.0 + 1.0 / math.log2(3)
    discounted = 1.0 / math.log2(3) + 1.0 / math.log2(4)

    assert perfect == pytest.approx(1.0)
    assert swapped == pytest.approx(discounted / ideal)
    assert ndcg_at_k(set(), ["a"], 3) == 0.0


def test_cutoff_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        precision_at_k({"a"}, ["a"], 0)


def test_constraint_matcher_rejects_unknown_names() -> None:
    actor = make_actor(derived_tags=frozenset({"marketing", "fintech"}))

    assert satisfies(actor, {"kind": "skill", "value": "marketing"})
    with pytest.raises(ValueError, match="Unknown skill"):
        satisfies(actor, {"kind": "skill", "value": "pottery"})
    with pytest.raises(ValueError, match="Unknown constraint kind"):
        satisfies(actor, {"kind": "hobby", "value": "pottery"})


def test_constraint_hit_rate_averages_each_requested_facet() -> None:
    actors = [
        make_actor(derived_tags=frozenset({"marketing", "fintech"})),
        make_actor(derived_tags=frozenset({"marketing"})),
        make_actor(derived_tags=frozenset()),
    ]
    constraints = [
        {"kind": "skill", "value": "marketing"},
        {"kind": "skill", "value": "fintech"},
    ]

    assert constraint_hit_rate(actors, constraints, 3) == pytest.approx((2 / 3 + 1 / 3) / 2)


def test_labels_are_exactly_the_profiles_that_meet_every_constraint() -> None:
    actors = load_actor_documents(ROOT / "data" / "profiles.json")
    labels = load_labels(ROOT / "data" / "labels.json")

    assert labels["k"] == 3
    assert len(labels["queries"]) == 8
    for item in labels["queries"]:
        matched = profiles_matching_constraints(actors, item["constraints"])
        assert matched == set(item["relevant_ids"])


def test_default_embedder_meets_the_label_contract(tmp_path: Path) -> None:
    actors = load_actor_documents(ROOT / "data" / "profiles.json")
    retriever = HybridRetriever.build(actors, cache_dir=tmp_path, embedder=HashingEmbedder())
    report = evaluate_retriever(retriever, load_labels(ROOT / "data" / "labels.json"), k=3)

    assert report["precision_at_k"] == 1.0
    assert report["recall_at_k"] == pytest.approx(0.8875)
    assert report["recall_at_5"] == 1.0
    assert report["mrr"] == 1.0
    assert report["ndcg_at_k"] == 1.0
    assert report["constraint_hit_rate"] == 1.0
    assert all(row["precision_at_k"] == 1.0 for row in report["queries"])


def test_checked_in_report_matches_a_fresh_eval(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    main(
        [
            "eval",
            "--report",
            str(report_path),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--embedder",
            "hashing",
        ]
    )

    committed = json.loads((ROOT / "outputs" / "eval_report.json").read_text(encoding="utf-8"))
    generated = json.loads(report_path.read_text(encoding="utf-8"))
    assert generated == committed


def test_eval_command_writes_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report_path = tmp_path / "report.json"
    main(
        [
            "eval",
            "--report",
            str(report_path),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--embedder",
            "hashing",
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["embedder"] == "hashing-v1-256"
    assert report["precision_at_k"] == 1.0
    assert set(report["ablations"]) == {"dense_only", "lexical_only", "dense_lexical", "facets_only", "hybrid"}
    assert "precision@3=1.0000" in capsys.readouterr().out


def test_ablations_cover_every_channel_preset(tmp_path: Path) -> None:
    actors = load_actor_documents(ROOT / "data" / "profiles.json")
    retriever = HybridRetriever.build(actors, cache_dir=tmp_path, embedder=HashingEmbedder())
    labels = load_labels(ROOT / "data" / "labels.json")

    ablations = evaluate_ablations(retriever, labels, k=3)
    hybrid = evaluate_retriever(retriever, labels, k=3)

    assert list(ablations) == ["dense_only", "lexical_only", "dense_lexical", "facets_only", "hybrid"]
    for name in ("dense_only", "lexical_only", "facets_only"):
        assert ablations["hybrid"]["precision_at_k"] >= ablations[name]["precision_at_k"]
        assert ablations["hybrid"]["recall_at_5"] >= ablations[name]["recall_at_5"]
    assert ablations["hybrid"]["precision_at_k"] == hybrid["precision_at_k"]
    assert ablations["hybrid"]["recall_at_k"] == hybrid["recall_at_k"]
    assert ablations["hybrid"]["recall_at_5"] == hybrid["recall_at_5"]
    assert ablations["hybrid"]["mrr"] == hybrid["mrr"]
    assert ablations["hybrid"]["ndcg_at_k"] == hybrid["ndcg_at_k"]
    assert ablations["hybrid"]["constraint_hit_rate"] == hybrid["constraint_hit_rate"]


def test_eval_ablation_flag_prints_the_channel_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(
        [
            "eval",
            "--ablation",
            "--report",
            str(tmp_path / "report.json"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--embedder",
            "hashing",
        ]
    )

    printed = capsys.readouterr().out
    assert "precision@3=1.0000" in printed
    assert "dense_only" in printed
    assert "facets_only" in printed
    assert "hybrid" in printed
