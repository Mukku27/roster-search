# Brace Actor Retrieval Prototype

This prototype reads natural-language queries from `queries.csv`, searches the people in `random_actors.json`, and writes ranked local JSON output to `outputs/results.json`.

## How to Run

```bash
python3 -m src.main --actors random_actors.json --queries queries.csv --output outputs/results.json --top-k 5
```

The code uses OpenRouter for both embeddings and final ranking. Set `OPENROUTER_API_KEY` before running.

No third-party Python packages are required; the code uses the standard library plus the OpenRouter HTTP API. The requirements file is kept as a note for reviewers:

```bash
python3 -m pip install -r requirements.txt
```

Run tests:

```bash
python3 -m unittest discover -s tests
```

## Environment

The runtime reads these environment variables:

- `OPENROUTER_API_KEY`
- `OPENROUTER_BASE_URL` for the API host, defaulting to `https://openrouter.ai/api/v1`
- `OPENROUTER_EMBEDDING_MODEL`, defaulting to `openai/text-embedding-3-small`
- `OPENROUTER_RETRIEVAL_MODEL`, defaulting to `openai/gpt-4o-mini`
- `OPENROUTER_APP_NAME`, used in request headers

An `.env.example` file is included as a template, and `.env` files stay untracked.

## Approach

The system is a local Python CLI, not a frontend or web API, because the assignment asks only for local JSON outputs. A server would add unrelated routing, deployment, and testing work.

The retrieval pipeline has five stages:

1. Load actors and queries.
2. Normalize actor records into `ActorDocument` objects.
3. Generate OpenRouter embeddings for actor documents and the query.
4. Shortlist likely matches by embedding similarity plus small exact-match boosts from parsed query signals.
5. Ask an OpenRouter chat model to rerank the shortlisted candidates.

This setup keeps the retrieval logic on OpenRouter instead of a local embedder or local lexical ranker. Embeddings handle fuzzy intent, exact signal boosts keep hard constraints visible, and the chat model reranks the shortlist using the actor profile fields and the parsed query signals.

## Data Representation

Each raw actor is transformed into one searchable document containing:

- Name, headline, bio, and location.
- Current title and company.
- Past work titles, companies, descriptions, and locations.
- Education fields.
- Derived tags such as `founder`, `marketing`, `fintech`, `machine learning`, `computer vision`, `mentor`, `advisor`, `startup`, and `fundraising`.

The text above goes into the embedding cache and into the reranker prompt.

Actor IDs use the primary platform identity:

```text
linkedin:davidthompson-fintech
```

This is deliberate. The raw data does not include a top-level person ID, and the nested `actor_id` fields inside work experience refer to companies or organizations, not the person.

## Query Understanding

The query parser is rule-based for explainability. It expands common aliases:

- `blr`, `bangalore` -> `bengaluru`
- `sf`, `san fran`, `bay area` -> `san francisco`
- `ml` -> `machine learning`, `artificial intelligence`, `deep learning`
- `vison` -> `vision`, `computer vision`
- `founders`, `co-founder` -> `founder`

It also extracts structured signals that are used for shortlist boosts and passed to the OpenRouter reranker:

- Locations
- Companies
- Roles
- Skills
- Intents such as mentorship, startup help, fundraising, and past-company matching

## Ranking Details

Semantic score:
- Cosine similarity between the query embedding and actor document embedding.
- Generated via OpenRouter's embeddings endpoint.

Retrieval score:
- Returned by an OpenRouter chat completion that reranks the embedding shortlist.
- The prompt includes the query, extracted signals, and compact actor summaries.

Shortlist boost:
- Before reranking, the system adds small deterministic boosts for exact location, company, role, skill, and intent matches.
- This helps queries such as `worked at Google` or `from blr good with ml` keep exact matches in the reranker candidate pool.

Final score:
- A blend of the semantic score and the reranker score, so the result order stays stable even when the model is a little noisy.

## Evaluation Snapshot

I checked the top result for each provided query against the fields used by the retriever:

| Query | Top result | Why it matches | Constraints satisfied |
| --- | --- | --- | --- |
| `Find founders in San Francisco` | Mike Patel (`linkedin:mikepatel-founder`) | Founder at HealthTech Innovations; located in San Francisco Bay Area | Yes: founder + SF/Bay Area |
| `Show me people who worked at Google` | Emily Rodriguez (`linkedin:emilyrodriguez-ux`) | Headline says Principal UX Designer at Adobe and Ex-Google | Yes: Google work history |
| `Marketing experts in fintech` | Priya Shah (`linkedin:priyashah-fintechmarketing`) | Director of Growth Marketing at Chime; Fintech Growth Expert | Yes: marketing + fintech |
| `someone from blr good with ml` | Arjun Menon (`linkedin:arjunmenon-ml-blr`) | Senior ML Engineer at Flipkart; Bangalore/Bengaluru location; recommendation systems | Yes: Bengaluru + ML |
| `someone who can mentor me for my startup for vison stuff` | Robert Johnson (`linkedin:robertjohnson-cvmentor`) | Computer Vision Expert; Startup Advisor; helps founders build vision AI products | Yes: mentor/advisor + startup + computer vision |

The generated output is stored in `outputs/results.json`. `outputs/debug_rankings.json` includes names, headlines, scores, and evidence used for this manual check.

## Example Defenses

Why not use a vector database?

The dataset has only 113 static records. A vector database would add infrastructure without improving quality. In-memory vector search is simpler, faster, and easier to explain. If the dataset grew substantially, the same embedding layer could move to FAISS, Chroma, Pinecone, or pgvector.

Why not use only embeddings?

Pure embeddings can miss exact constraints. The query `worked at Google` should be answered by company-history evidence, not just semantic similarity. Hybrid retrieval keeps semantic flexibility while preserving exact matches.

Why use OpenRouter for ranking?

It keeps the whole retrieval stack on one provider and removes the local embedder dependency. The shortlist still comes from vector similarity, but the final ordering is model-driven and easier to adapt if the query language changes.

Why platform identity as `actor_id`?

Every actor has a unique primary platform identity. The nested `actor_id` fields in work history are not person IDs, so using them would produce misleading output.
