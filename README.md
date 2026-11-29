# Roster

Roster ranks people in a professional directory from a natural-language query. It combines a dense embedding of each profile with structured facets for location, employer, role, skill, and intent, then returns a score and the evidence behind it.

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

Commands expect to be run from the repository root, where `data/` lives.

## What gets returned

`outputs/results.json` contains one block per query:

```json
{
  "query": "Find founders in San Francisco",
  "embedder": "hashing-v1-256",
  "results": [
    {
      "actor_id": "directory:jonah-ellison",
      "score": 0.788,
      "evidence": ["dense:0.7307", "location:san francisco", "role:founder"]
    }
  ]
}
```

`actor_id` is the primary platform identity, not an id buried in a job record. `score` is in `[0, 1]`. `evidence` lists the dense similarity and each facet that fired. `outputs/debug_rankings.json` adds the name and headline for reading the ranking by hand.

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

For every profile:

1. Embed the expanded query and compare it to the profile vector with cosine similarity, rescaled from `[-1, 1]` to `[0, 1]`.
2. Combine that similarity with the facet hits: `0.75 * dense + location + company + role + skills + intents + completeness`.
3. Clamp the sum to `[0, 1]` and sort. Ties break on the unclamped sum, then on `actor_id`.

Facet weights live in `roster/features.py`: 0.12 location, 0.14 company, 0.12 founder, 0.10 per skill group, 0.08 per intent group, and 0.10 when every requested skill group and every requested intent group matches. The evidence list shows the unscaled dense similarity, not the 0.75 term.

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
tests/            unit tests and the directory tag contract
outputs/          generated rankings from `roster run`
```

## Development

```bash
pytest
python -m roster --help
```

The default test run never calls the network. OpenRouter is covered with a fake HTTP response.

## License

MIT. See [LICENSE](LICENSE).
