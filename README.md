# Roster

Rank people in a professional directory from a natural-language query. Each hit comes back with a score and the evidence that produced it.

[![Tests](https://github.com/Mukku27/roster-search/actions/workflows/tests.yml/badge.svg)](https://github.com/Mukku27/roster-search/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Roster fuses three signals that fail in different ways: a dense embedding, BM25, and structured facets for location, employer, role, skill, and intent. The directory in this repository is fictional, so a clone ranks people with no API key and no external service.

38 profiles · 8 labeled queries · no runtime dependencies

## Quick start

Python 3.11 or newer. Run the commands from the repository root, where `data/` lives.

```bash
git clone https://github.com/Mukku27/roster-search.git
cd roster-search
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m roster search "marketing experts in fintech" --top-k 3
```

Rank every demo query, then check the regression numbers:

```bash
python -m roster run
python -m roster eval
pytest
```

`roster run` writes `outputs/results.json` and `outputs/debug_rankings.json`. `roster eval` writes `outputs/eval_report.json`.

## A result

```json
{
  "query": "marketing experts in fintech",
  "embedder": "hashing-v1-256",
  "results": [
    {
      "actor_id": "directory:priya-shah",
      "score": 0.8026,
      "evidence": ["dense:0.7331", "lexical:0.9968", "skill:fintech", "skill:marketing"]
    },
    {
      "actor_id": "directory:noah-klein",
      "score": 0.7582,
      "evidence": ["dense:0.6514", "lexical:1.0000", "skill:fintech", "skill:marketing"]
    },
    {
      "actor_id": "directory:rebecca-stone",
      "score": 0.7554,
      "evidence": ["dense:0.6519", "lexical:0.9844", "skill:fintech", "skill:marketing"]
    }
  ]
}
```

`actor_id` is the primary platform identity. `score` is in `[0, 1]`. `evidence` lists the dense similarity, the normalized BM25 score, and each facet that fired. The debug file adds the name and headline, which is the version to read by hand.

## How a person is indexed

One person is one document. A constraint such as "a founder in San Francisco" or "a marketer who worked at a fintech company" belongs to the whole person, so job records stay inside that document.

The indexed text includes:

- name, headline, bio, and current location
- current title and company
- past titles, companies, descriptions, and locations
- education
- canonical tags such as `founder`, `marketing`, `fintech`, `machine learning`, and `computer vision`
- location aliases, so a profile that says Bangalore also carries `bengaluru` and `blr`

Tags come from one vocabulary in `roster/facets.py`, shared with the query parser. `ml` and the typo `vison` fold to canonical skills. `sf`, `bay area`, and `blr` fold to canonical locations. Employer names are read from the directory, with a few aliases (`Google Research` and `Alphabet` count as Google). An employer on the fintech list, such as Stripe, Plaid, or Brex, sets the `fintech` tag even when the biography never uses the word.

The schema and the label rule are in [data/README.md](data/README.md).

## How a query is ranked

Every profile is scored in one exact pass.

```text
score = clamp(0.55 * dense + 0.20 * lexical + facet weights)
```

| Channel | What it measures | Weight |
| --- | --- | ---: |
| Dense | Cosine similarity, rescaled from `[-1, 1]` to `[0, 1]` | 0.55 |
| Lexical | Okapi BM25, min-max normalized inside the query | 0.20 |
| Location | Gazetteer match | 0.12 |
| Company | Employer field or an employment phrase | 0.14 |
| Role | `founder` | 0.12 |
| Skill | One weight per matched group | 0.10 |
| Intent | One weight per matched group | 0.08 |
| Completeness | Every requested skill group and intent group matches | 0.10 |

Ties break on the unclamped sum, then on `actor_id`. The weights live in `roster/ranker.py` and `roster/features.py`.

The default embedder, `hashing-v1-256`, hashes tokens and adjacent token pairs into 256 signed buckets. It is deterministic, local, and lexical: profiles that share words score well. A paraphrase that shares no words needs a hosted embedding model.

```bash
cp .env.example .env
# set OPENROUTER_API_KEY
python -m roster run --embedder openrouter
```

Query text is sent as `search_query` and profile text as `search_document`. Set `OPENROUTER_EMBEDDING_MODEL` to change the model. Vectors are cached under `.cache/embeddings/` by model name and document text.

The full account of parsing, company matching, fusion, and what was left out on purpose is in [docs/architecture.md](docs/architecture.md).

## What the numbers mean

`python -m roster eval` scores `data/labels.json` with the default hashing embedder.

| Metric | Result |
| --- | ---: |
| Precision@3 | 1.000 |
| Recall@3 | 0.8875 |
| Recall@5 | 1.000 |
| MRR | 1.000 |
| nDCG@3 | 1.000 |
| Constraint hit rate@3 | 1.000 |

Recall@3 is below 1 because three queries have more than three relevant people. Recall@5 is 1: every labeled person is inside the top five, ahead of the near misses. With binary labels and at least three relevant people on every query, nDCG@3 is 1 whenever precision@3 is 1. Recall@5 is the number that moves if a labeled person falls behind a distractor.

These eight queries are a constructed regression set. The directory was written so each query has a clear relevant set and a clear near miss. The table says the default configuration still separates them. It describes this directory and these queries. [docs/evaluation.md](docs/evaluation.md) defines every metric and the label rule.

## Design choices

The directory is small enough that an exact in-memory scan is the right index. Parsing, features, and the embedder are separate from that scan, so a larger corpus can move the same vectors into an approximate index without changing the facet layer.

Facet weights carry the hard constraints. "Worked at Google" prefers an employment record over a biography that only mentions the company, and the hit is named in the output. On a directory this size, that is easier to inspect than a cross-encoder or a chat reranker, and it adds no extra model call.

The facet weights are constants. Eight queries is too small a set to fit a weight vector and then quote the same queries as accuracy.

## Limits

- `hashing-v1-256` scores shared words. A paraphrase with no shared words needs `--embedder openrouter`.
- The metric table covers the eight queries in `data/queries.csv`, written together with this directory.
- Retrieval is an exact in-memory scan of 38 profiles. The parser and the facet weights do not depend on that choice.

## Repository map

| Path | What it is |
| --- | --- |
| [README.md](README.md) | What Roster is, how to run it, and how to read the headline numbers |
| [docs/architecture.md](docs/architecture.md) | Channels, weights, parsing, and the choices left out on purpose |
| [docs/evaluation.md](docs/evaluation.md) | Label rule, metric definitions, and how to regenerate the report |
| [data/README.md](data/README.md) | Profile schema, demo queries, and what belongs in a committed directory |
| `roster/` | Retrieval library and CLI |
| `tests/` | Unit tests and the directory ranking contract |
| `outputs/` | Rankings and the checked-in eval report |

## Develop

```bash
pytest
python -m roster eval
python -m roster --help
```

The default test run never calls the network. OpenRouter is covered with a fake HTTP response. GitHub Actions runs the same tests and `roster eval` on Python 3.11 and 3.12.

## License

MIT. See [LICENSE](LICENSE).
