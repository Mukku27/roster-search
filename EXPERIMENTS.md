# Retrieval Experiments

This file archives the experiments that were run against the actor retrieval pipeline. The experiment runner has been removed from the final runtime code after the winning settings were embedded into `src.main` and `src.retriever`; the saved JSON results remain under `outputs/experiments/`. Command blocks below are historical and are not runnable in the final cleaned-up repository.

A small final post-review ranking tweak, the skill-intent completeness boost in `src.retriever`, is reflected in `outputs/results.json` but was not part of the archived experiment runner.

| Experiment | What to change | Why | Measure | Keep if | Complexity | Status |
|---|---|---|---|---|---|---|
| Representation ablation | Compare profile-only vs profile+work+education+tags | Validates data modeling | Top-3 relevance per query | Full representation improves relevance | Low | Completed; final code uses full |
| Exact signal boosts | Add small boosts for company/location/role/skill matches | Helps hard constraints | Constraint hits in top 3 | More exact matches without hurting relevance | Low | Completed; final code enables boosts |
| Skill-intent completeness | Add a small bonus for actors matching both parsed skill and intent groups | Fixes mixed queries such as mentor + startup + vision | Manual top-3 check | Full constraint matches outrank partial matches | Low | Final post-review tweak; code enabled |
| Candidate pool size | Try 8, 12, 20, 50 | Checks recall before final ranking | Relevant candidates entering pool, runtime | Larger pool improves recall meaningfully | Low | Completed; final code uses 12 |
| Reranker on/off | Compare embedding-only vs LLM reranked | Tests whether LLM is useful | Top-3 relevance, consistency, cost | Reranker improves quality enough to justify API | Low | Completed; final code disables reranker |
| Embedding model | Try OpenRouter models `google/gemini-embedding-2-preview`, `perplexity/pplx-embed-v1-0.6b`, `qwen/qwen3-embedding-4b` | Tests quality tradeoff | Relevance, setup friction, runtime | Better relevance or similar relevance with lower runtime/setup friction | Medium | Completed; final code defaults to OpenAI small |
| True cosine vs dot product | Normalize vectors before scoring | Aligns implementation with README | Ranking changes and relevance | Rankings improve or remain stable with clearer math | Low | Completed; final code uses cosine |

## Experiment 1: Representation Ablation

Goal: determine whether embeddings should be generated from only the raw profile fields or from the fuller representation that includes work, education, and derived tags.

Historical command before runner removal, not runnable in the final repository:

```bash
python3 -m src.experiments representation-ablation \
  --actors random_actors.json \
  --queries queries.csv \
  --output outputs/experiments/representation_ablation.json \
  --top-k 5
```

Variants:

- `profile`: embeds only raw profile fields: name, headline, bio, location.
- `full`: embeds profile fields plus current role/company, work companies, work titles, work descriptions, work locations, education, and derived tags.

Primary metric:

- `top3_relevance`: average number of relevant results in the top 3, divided by 3, across all queries.

Tie breakers:

- `queries_with_relevant_top3`: number of queries where at least one relevant actor appears in the top 3.
- `average_runtime_seconds`: useful once the dataset or candidate pool grows.

Decision rule:

- Keep `full` if it improves top-3 relevance, recovers more query constraints, or ties profile-only while providing clearer evidence for future exact-signal and reranker experiments.

## Experiment 2: Exact Signal Boosts

Goal: determine whether deterministic boosts for parsed hard constraints improve the candidate shortlist before reranking.

Historical command before runner removal, not runnable in the final repository:

```bash
python3 -m src.experiments exact-signal-boosts \
  --actors random_actors.json \
  --queries queries.csv \
  --output outputs/experiments/exact_signal_boosts.json \
  --top-k 5
```

Variants:

- `boosts_off`: ranks the candidate pool by embedding similarity only.
- `boosts_on`: adds small boosts for exact location, company, role, skill, and intent matches before selecting the reranker candidate pool.

Primary metric:

- `top3_constraint_hit_rate`: fraction of expected query constraints matched by the top 3 results.

Tie breakers:

- `top3_relevance`: average number of fully relevant results in the top 3, divided by 3, across all queries.
- `queries_with_relevant_top3`: number of queries where at least one fully relevant actor appears in the top 3.

Decision rule:

- Keep boosts enabled if they improve constraint hit rate or preserve relevance while improving hard-constraint coverage.

## Experiment 3: Candidate Pool Size

Goal: determine whether increasing the reranker candidate pool improves recall enough to justify extra reranking context and latency.

Historical command before runner removal, not runnable in the final repository:

```bash
python3 -m src.experiments candidate-pool-size \
  --actors random_actors.json \
  --queries queries.csv \
  --output outputs/experiments/candidate_pool_size.json \
  --top-k 5 \
  --pool-sizes 8,12,20,50
```

Variants:

- `pool_8`, `pool_12`, `pool_20`, and `pool_50`: the number of shortlisted candidates sent to the reranker.

Primary metric:

- `candidate_pool_recall`: fraction of all labeled relevant actors that enter the reranker candidate pool.

Tie breakers:

- `top3_relevance`: final top-3 quality after reranking.
- `top3_constraint_hit_rate`: expected query constraints covered by the final top 3.
- `average_runtime_seconds`: end-to-end runtime per query.

Decision rule:

- Keep the smallest pool size that preserves final top-3 quality unless a larger pool gives a meaningful candidate-pool recall gain without unacceptable runtime cost.

Latest validation:

| Variant | Candidate pool recall | Top-3 constraint hit rate | Top-3 relevance | Relevant top-3 queries | Avg runtime seconds |
|---|---:|---:|---:|---:|---:|
| `pool_8` | 0.7921 | 0.9778 | 0.9333 | 5/5 | 14.1508 |
| `pool_12` | 0.9714 | 1.0000 | 1.0000 | 5/5 | 7.4790 |
| `pool_20` | 1.0000 | 0.9778 | 0.9333 | 5/5 | 9.8621 |
| `pool_50` | 1.0000 | 0.9556 | 0.9333 | 5/5 | 13.3984 |

Evaluation:

- `pool_12` is the best current setting. It is the smallest pool with perfect final top-3 relevance and constraint coverage on the benchmark.
- `pool_20` and `pool_50` recover every labeled relevant actor into the candidate pool, but final top-3 quality drops because the reranker has more distractors.
- `pool_8` is too small for recall-sensitive queries, especially Google alumni and vision/startup mentorship.

## Experiment 4: Reranker On/Off

Goal: determine whether the OpenRouter chat reranker improves final ranking quality enough to justify the extra API calls and latency.

Historical command before runner removal, not runnable in the final repository:

```bash
python3 -m src.experiments reranker-on-off \
  --actors random_actors.json \
  --queries queries.csv \
  --output outputs/experiments/reranker_on_off.json \
  --top-k 5 \
  --candidate-pool-size 12
```

Variants:

- `embedding_only`: uses deterministic shortlist ranking without chat reranking.
- `llm_reranked`: sends the candidate pool to the OpenRouter chat model for final ordering.

Primary metric:

- `top3_relevance`: average number of fully relevant results in the top 3, divided by 3, across all queries.

Tie breakers:

- `top3_constraint_hit_rate`: expected query constraints covered by the final top 3.
- `average_runtime_seconds`: end-to-end runtime per query.
- `estimated_reranker_calls`: number of chat reranker calls, used as a cost proxy.

Decision rule:

- Keep the reranker only if it improves top-3 relevance or constraint coverage enough to justify the extra calls and latency.

Latest validation:

| Variant | Top-3 relevance | Top-3 constraint hit rate | Relevant top-3 queries | Estimated reranker calls | Avg runtime seconds |
|---|---:|---:|---:|---:|---:|
| `embedding_only` | 0.9333 | 0.9778 | 5/5 | 0 | 1.8088 |
| `llm_reranked` | 0.9333 | 0.9778 | 5/5 | 5 | 7.6986 |

Evaluation:

- The reranker did not improve relevance or constraint coverage on the current benchmark.
- Rankings were identical across all 5 queries.
- `embedding_only` is the better current setting because it preserves quality while removing chat reranker calls and reducing runtime.

## Experiment 5: Embedding Model

Goal: compare embedding model quality, runtime, and setup friction under the current best retrieval settings.

Historical command before runner removal, not runnable in the final repository:

```bash
python3 -m src.experiments embedding-model \
  --actors random_actors.json \
  --queries queries.csv \
  --output outputs/experiments/embedding_model.json \
  --top-k 5 \
  --candidate-pool-size 12
```

Variants:

- `openai/text-embedding-3-small`: current baseline.
- `google/gemini-embedding-2-preview`
- `perplexity/pplx-embed-v1-0.6b`
- `qwen/qwen3-embedding-4b`

Primary metric:

- `top3_relevance`: average number of fully relevant results in the top 3, divided by 3, across all queries.

Tie breakers:

- `top3_constraint_hit_rate`: expected query constraints covered by the final top 3.
- `average_runtime_seconds`: end-to-end runtime per query.
- `setup_friction`: provider/model errors or special setup required.

Decision rule:

- Keep the model with the best relevance and constraint coverage, unless another model ties while being meaningfully faster and equally easy to run.

Latest validation:

| Variant | Status | Top-3 relevance | Top-3 constraint hit rate | Relevant top-3 queries | Avg runtime seconds | Setup friction |
|---|---|---:|---:|---:|---:|---|
| `openai/text-embedding-3-small` | ok | 0.9333 | 0.9778 | 5/5 | 1.2646 | none |
| `google/gemini-embedding-2-preview` | error | 0.0000 | 0.0000 | 0/5 | 0.3456 | returned 0 vectors for 113 input texts |
| `perplexity/pplx-embed-v1-0.6b` | ok | 0.9333 | 0.9778 | 5/5 | 1.6473 | none |
| `qwen/qwen3-embedding-4b` | ok | 0.9333 | 0.9778 | 5/5 | 1.9791 | none |

Evaluation:

- Keep `openai/text-embedding-3-small` for now. It tied the successful challengers on relevance and constraint coverage while being fastest.
- `perplexity/pplx-embed-v1-0.6b` and `qwen/qwen3-embedding-4b` are viable fallbacks, but neither improved benchmark quality.
- `google/gemini-embedding-2-preview` is not viable through the current OpenRouter embeddings path because it returned no vectors for the actor batch.

## Experiment 6: True Cosine vs Dot Product

Goal: determine whether normalizing vectors before scoring changes rankings or relevance compared with unnormalized dot-product scoring.

Historical command before runner removal, not runnable in the final repository:

```bash
python3 -m src.experiments true-cosine-vs-dot-product \
  --actors random_actors.json \
  --queries queries.csv \
  --output outputs/experiments/true_cosine_vs_dot_product.json \
  --top-k 5 \
  --candidate-pool-size 12
```

Variants:

- `dot_product`: ranks by unnormalized dot product, min-max normalized for score blending with exact boosts.
- `cosine`: ranks by true cosine similarity, normalized to `[0, 1]`.

Primary metric:

- `top3_relevance`: average number of fully relevant results in the top 3, divided by 3, across all queries.

Tie breakers:

- `top3_constraint_hit_rate`: expected query constraints covered by the final top 3.
- `ranking_changes`: queries where top-3 actor IDs differ between dot product and cosine.
- `average_runtime_seconds`: end-to-end runtime per query.

Decision rule:

- Keep `cosine` if it improves or ties relevance while matching the README math and keeping rankings stable enough.

Latest validation:

| Variant | Top-3 relevance | Top-3 constraint hit rate | Relevant top-3 queries | Ranking changes vs dot product | Avg runtime seconds |
|---|---:|---:|---:|---:|---:|
| `dot_product` | 0.9333 | 0.9778 | 5/5 | baseline | 5.5448 |
| `cosine` | 0.9333 | 0.9778 | 5/5 | 0 | 1.6545 |

Evaluation:

- Keep `cosine`. It ties dot product on relevance and constraint coverage, produces identical top-3 rankings on the benchmark, and matches the README's stated similarity math.
- Dot product did not provide any quality benefit and was slower in this run.
