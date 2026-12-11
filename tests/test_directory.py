from __future__ import annotations

import re
from pathlib import Path

from roster.corpus import load_actor_documents, load_queries


ROOT = Path(__file__).resolve().parents[1]
ML = frozenset({"machine learning", "artificial intelligence"})
FOUNDER = frozenset({"founder", "startup"})
MENTOR = frozenset({"mentor", "advisor"})

EXPECTED_TAGS = {
    "directory:maya-kapoor": FOUNDER,
    "directory:jonah-ellison": FOUNDER,
    "directory:lena-ortiz": FOUNDER,
    "directory:arun-deshpande": FOUNDER,
    "directory:imani-cole": FOUNDER,
    "directory:helen-cho": FOUNDER | MENTOR | frozenset({"computer vision"}),
    "directory:chris-dalton": frozenset(),
    "directory:priya-shah": frozenset({"marketing", "fintech"}),
    "directory:elena-vasquez": frozenset({"marketing", "fintech"}),
    "directory:rebecca-stone": frozenset({"marketing", "fintech"}),
    "directory:noah-klein": frozenset({"marketing", "fintech"}),
    "directory:david-okonkwo": frozenset({"marketing"}),
    "directory:samir-shah": frozenset({"fintech"}),
    "directory:jordan-hale": frozenset({"fintech"}),
    "directory:hannah-brooks": frozenset(),
    "directory:leo-martins": frozenset(),
    "directory:nina-choudhury": frozenset(),
    "directory:farah-qureshi": ML,
    "directory:owen-blake": frozenset(),
    "directory:meera-iyer": ML,
    "directory:rohan-gupta": ML | frozenset({"fintech"}),
    "directory:anika-bose": ML,
    "directory:yuki-tanaka": ML | MENTOR | frozenset({"startup"}),
    "directory:felix-nguyen": ML,
    "directory:caleb-ward": ML,
    "directory:rita-alvarez": ML,
    "directory:divya-nair": frozenset(),
    "directory:victor-alvarez": MENTOR | frozenset({"startup", "computer vision"}),
    "directory:paul-adler": MENTOR | frozenset({"startup", "computer vision"}),
    "directory:grace-liu": frozenset({"computer vision"}),
    "directory:tom-becker": MENTOR | frozenset({"startup", "fundraising"}),
    "directory:nora-feldman": MENTOR | frozenset({"startup", "fundraising"}),
    "directory:ruth-keller": MENTOR | frozenset({"startup", "fundraising"}),
    "directory:amira-hassan": frozenset({"startup", "fundraising"}),
    "directory:sofia-rossi": frozenset(),
    "directory:kenji-sato": frozenset(),
    "directory:patrick-oneil": frozenset(),
    "directory:carlos-mendes": frozenset(),
}


def test_directory_tags_match_the_benchmark_contract() -> None:
    actors = load_actor_documents(ROOT / "data" / "profiles.json")
    actual = {actor.actor_id: actor.derived_tags for actor in actors}

    assert actual == EXPECTED_TAGS


def test_directory_ids_are_unique_and_queries_load() -> None:
    actors = load_actor_documents(ROOT / "data" / "profiles.json")
    ids = [actor.actor_id for actor in actors]

    assert len(ids) == len(set(ids))
    assert len(load_queries(ROOT / "data" / "queries.csv")) == 8


def test_published_directory_has_no_contact_details_or_private_urls() -> None:
    raw = (ROOT / "data" / "profiles.json").read_text(encoding="utf-8")

    assert "s3://" not in raw.lower()
    assert "@" not in raw
    assert "$oid" not in raw
    assert "$date" not in raw
    assert re.search(r"\bbrace\b", raw, flags=re.IGNORECASE) is None
    assert "http://" not in raw.lower()
    assert "https://" not in raw.lower()
