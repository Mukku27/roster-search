# Brace Actor Retrieval Prototype

This prototype reads natural-language queries from `queries.csv`, searches the people in `random_actors.json`, and writes ranked local JSON output to `outputs/results.json`.

## How to Run

Use Python 3.10+ and an OpenRouter API key. The project has no third-party Python package requirements.

```bash
cp .env.example .env
# Add OPENROUTER_API_KEY to .env
```

```bash
python3 -m src.main --actors random_actors.json --queries queries.csv --output outputs/results.json --top-k 5
```

Set `OPENROUTER_API_KEY` before running. The retrieval path uses OpenRouter only for embeddings; final ranking is deterministic local Python.

```bash
python3 -m unittest discover -s tests
```

## Environment

The runtime reads these environment variables:

- `OPENROUTER_API_KEY`
- `OPENROUTER_BASE_URL`, defaulting to `https://openrouter.ai/api/v1`
- `OPENROUTER_EMBEDDING_MODEL`, defaulting to `openai/text-embedding-3-small`
- `OPENROUTER_APP_NAME`, used in request headers

## Approach

The final system is a local Python CLI because the assignment asks for local JSON outputs, not a frontend or API. A server or vector database would add infrastructure without improving the 113-record benchmark.

The chosen retrieval path uses the best-performing configuration from the experiments plus one final completeness tie-breaker:

| Choice | Selected value | Reason |
| --- | --- | --- |
| Actor representation | Full profile + work + education + tags | Tied profile-only on metrics, ran faster, and gives clearer evidence for company/history queries. |
| Embedding model | `openai/text-embedding-3-small` | Tied the successful alternatives on relevance and constraint coverage while being fastest. |
| Similarity | True cosine similarity | Tied dot product, produced identical top-3 rankings, and matches the stated math. |
| Exact signals | Enabled | Tied quality while being faster in validation and protects hard constraints such as company and location. |
| Constraint completeness | Enabled | Adds a small deterministic bonus when a result satisfies both parsed skill and intent groups. |
| Candidate pool | 12 | Only tested pool with perfect top-3 relevance and perfect constraint coverage. |
| LLM reranker | Disabled | It did not improve the benchmark and added API calls and latency. |

## Data Representation

Each actor becomes one searchable document containing:

- Name, headline, bio, and location.
- Current title and company.
- Past work titles, companies, descriptions, and locations.
- Education fields.
- Derived tags such as `founder`, `marketing`, `fintech`, `machine learning`, `computer vision`, `mentor`, `advisor`, `startup`, and `fundraising`.

The same full representation is embedded and used for local ranking evidence. Actor IDs use the primary platform identity, for example:

```text
linkedin:davidthompson-fintech
```

This avoids using nested work-experience `actor_id` values, which identify organizations rather than the person.

## Query Understanding and Ranking

The query parser is intentionally rule-based for explainability. It extracts only the high-signal constraints needed for this dataset: location aliases such as `blr`, `sf`, and `bay area`; company aliases such as `google`; role aliases such as `founder`; skill aliases such as `ml`, `marketing`, `fintech`, and the typo `vison`; and intent terms such as `mentor`, `startup`, `fundraising`, `worked at`, and `good with`.

It is not meant to be a broad natural-language parser. Unrecognized wording stays in the expanded query text, so embeddings still provide soft semantic matching while the explicit rules protect obvious hard constraints.

Ranking works as:

1. Embed the expanded query with OpenRouter.
2. Compute true cosine similarity against each actor document embedding.
3. Add small deterministic boosts for exact location, company, role, skill, intent, and skill-intent completeness matches.
4. Return the top results from the best 12-candidate shortlist, with scores normalized within the query.

This hybrid approach keeps fuzzy semantic matching while making hard constraints visible. For example, `worked at Google` is helped by exact company-history matching, while `startup for vison stuff` benefits from semantic search plus derived `startup`, `mentor`, and `computer vision` tags.

## Evaluation Snapshot

Using the saved experiment results, the base embedding-only configuration achieved:

- Top-3 relevance: `0.9333`
- Top-3 constraint hit rate: `0.9778`
- Queries with at least one relevant top-3 result: `5/5`
- Average runtime in the final embedding-only experiment: `1.8088s` per query

After adding the final constraint-completeness boost, the current generated output in `outputs/results.json` passes this compact manual check:

| Query | Expected signals | Top-3 check |
| --- | --- | --- |
| `Find founders in San Francisco` | founder, San Francisco | 3/3 match |
| `Show me people who worked at Google` | past Google experience | 3/3 match |
| `Marketing experts in fintech` | marketing, fintech | 3/3 match |
| `someone from blr good with ml` | Bengaluru, machine learning | 3/3 match |
| `someone who can mentor me for my startup for vison stuff` | mentor, startup, computer vision | 3/3 match |

The only archived experiment with `1.0000` top-3 relevance and `1.0000` constraint hit rate was the 12-candidate-pool run; that pool size is now the baked-in default.

## Contrarian Choices

Why not use a vector database?

The dataset has only 113 static records. In-memory cosine search is simpler, faster to review, and easier to explain. If the dataset grows, the embedding layer can move to FAISS, Chroma, Pinecone, or pgvector without changing the representation strategy.

Why not use only embeddings?

Pure embeddings can miss exact constraints. A company-history query should respect structured work evidence, not only semantic closeness.

Why not keep the LLM reranker?

The reranker tied the deterministic ranker on relevance and constraint coverage but was much slower and required chat-completion calls. For this benchmark, the simpler deterministic hybrid ranker is the stronger engineering choice.
