# Roster

Roster ranks people in a professional directory from a natural-language query. It combines a dense embedding, BM25, and structured facets for location, employer, role, skill, and intent, then returns a score and the evidence behind it.

The checked-in directory is fictional, so the project runs from a clone with no API key and no external services. A semantic embedding model is optional.

## Quickstart

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m roster search "marketing experts in fintech" --top-k 3
```

Rank every demo query and write JSON:

```bash
python -m roster run
pytest
```

`roster` looks for `data/` in the working directory first, then next to the source checkout, so `roster search` works from any directory after `pip install -e .`. `pytest` still runs from the repository root.

## What gets returned

`outputs/results.json` contains one block per query:

```json
{
  "query": "Find founders in San Francisco",
  "embedder": "hashing-v1-256",
  "results": [
    {
      "actor_id": "directory:jonah-ellison",
      "score": 0.8414,
      "evidence": [
        "dense:0.7307",
        "lexical:0.9974",
        "location:san francisco",
        "role:founder"
      ]
    }
  ]
}
```

`actor_id` is the primary platform identity, not an id buried in a job record. `score` is in `[0, 1]`. `evidence` lists the dense similarity, the normalized BM25 score, and each facet that fired. `outputs/debug_rankings.json` adds the name and headline for reading the ranking by hand.

## How a profile becomes searchable

Each person is one document. The indexed text includes:

- name, headline, bio, and current location
- current title and company
- past titles, companies, descriptions, and locations
- education
- canonical tags such as `founder`, `marketing`, `fintech`, `machine learning`, and `computer vision`
- location aliases, so a profile that says Bangalore also carries `bengaluru` and `blr`

Job records are not separate documents. Constraints like "a founder in San Francisco" or "a marketer who worked at a fintech company" only make sense on the whole person.

Tags come from a controlled vocabulary in `roster/facets.py`. The same vocabulary parses the query. `ml` and the typo `vison` fold to canonical skills. `sf`, `bay area`, and `blr` fold to canonical locations. Employer names are read from the directory itself, with a few aliases (`Google Research` and `Alphabet` count as Google).

A company in the fintech employer list (Stripe, Plaid, Brex, and the rest of that list) sets the `fintech` tag even when the biography never uses the word.

## How ranking works

Every profile is scored. There is no approximate index and no model reranker.

```text
score = clamp(0.55 * dense + 0.20 * lexical + facet weights)
```

- `dense` is cosine similarity rescaled from `[-1, 1]` to `[0, 1]`.
- `lexical` is Okapi BM25, min-max normalized across the directory for that query.
- Facet weights, from `roster/features.py`: 0.12 location, 0.14 company, 0.12 founder, 0.10 per skill group, 0.08 per intent group, and 0.10 when every requested skill group and every requested intent group matches.

Ties break on the unclamped sum, then on `actor_id`. Evidence lists the unweighted dense and lexical values plus each facet that fired. The longer version, including why the default embedder and BM25 are correlated, is in [docs/architecture.md](docs/architecture.md).

The default embedder is `hashing-v1`, a signed feature hash over tokens and token pairs. It is deterministic and local. It is not a semantic model: profiles that share words score well, and paraphrases that share no words do not. Use it for tests, demos, and as a stand-in when no API key is available.

To score with a hosted embedding model:

```bash
cp .env.example .env
# set OPENROUTER_API_KEY
python -m roster run --embedder openrouter
```

Query text is sent as `search_query` and profile text as `search_document`, which matters for models that use different encoders for the two sides. Set `OPENROUTER_EMBEDDING_MODEL` to change the model. Vectors are cached under `.cache/embeddings/` by model name and document text.

## Why this shape

The directory is small enough that an exact in-memory scan is the right index. Parsing, features, and the embedder are separate from that scan, so a larger corpus can move the same vectors into an approximate index without changing the facet layer.

Facet weights are there because cosine alone misses hard constraints. "Worked at Google" should prefer employment evidence over a biography that merely mentions the company. Each hit is named in the output.

An LLM reranker is not part of the path. On a directory this size the facet features are cheaper to inspect and do not add another model call to the latency.

## Project layout

```text
roster/           retrieval library and CLI
data/             fictional directory, demo queries, and the schema notes
docs/             retrieval architecture and evaluation notes
tests/            unit tests, BM25 checks, and the directory ranking contract
outputs/          generated rankings from `roster run`
```

## Evaluation

`python -m roster eval` scores `data/labels.json` with the default hashing embedder and writes `outputs/eval_report.json`.

| Metric | Result |
| --- | ---: |
| Precision@3 | 1.000 |
| Recall@3 | 0.8875 |
| Recall@5 | 1.000 |
| MRR | 1.000 |
| nDCG@3 | 1.000 |
| Constraint hit rate@3 | 1.000 |

Recall@3 is below 1 because three queries have more than three relevant people. Recall@5 is 1: every labeled person is inside the top five, ahead of the near misses. With binary labels and at least three relevant people, nDCG@3 is 1 whenever precision@3 is 1, so recall@5 is the number that moves if a relevant person falls behind a distractor.

These queries are a constructed regression set, not a held-out sample. The directory was written so each query has a clear relevant set and a clear near miss. The table says the default configuration still separates them. It does not estimate performance on wording nobody has read.

`roster eval` also records five channel weightings. `roster eval --ablation` prints them.

| Configuration | Precision@3 | Recall@3 | Recall@5 | MRR | nDCG@3 | Constraint hit rate@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense_only | 0.7917 | 0.6896 | 0.8854 | 0.8750 | 0.7716 | 0.8681 |
| lexical_only | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |
| dense_lexical | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |
| facets_only | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |

The hashing embedder alone lets near misses into the top three. BM25 alone, the facets alone, and the full hybrid tie on this set. The labels are the facet constraints, and the biographies were written so the lexical channel separates the same people, so the tie is expected. The table shows that the hashing channel is the one that needs the others. It does not show that the published weights beat BM25 on any other wording. Details are in [docs/evaluation.md](docs/evaluation.md).

## Development

```bash
ruff check .
mypy roster tests
pytest
python -m roster --help
```

The default test run never calls the network. OpenRouter is covered with a fake HTTP response.

## License

MIT. See [LICENSE](LICENSE).
