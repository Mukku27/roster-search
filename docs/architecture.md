# Retrieval architecture

Roster answers a natural-language query with a ranked list of people. The score is a weighted sum of three channels that fail in different ways: a dense vector, BM25, and structured facets derived from the profile.

```mermaid
flowchart LR
  query[Query] --> parser[Facet parser]
  query --> denseQ[Query embedding]
  query --> lexicalQ[BM25 query tokens]
  profiles[Profile JSON] --> docs[Document builder]
  docs --> denseD[Document embeddings]
  docs --> lexicalD[BM25 index]
  docs --> facets[Tags and employers]
  parser --> features[Facet features]
  facets --> features
  denseQ --> cosine[Cosine]
  denseD --> cosine
  lexicalQ --> bm25[BM25]
  lexicalD --> bm25
  cosine --> fuse[Weighted sum]
  bm25 --> fuse
  features --> fuse
  fuse --> hits[Ranked hits and evidence]
```

The checked-in directory has 38 profiles. Every profile is scored on every query. An approximate nearest-neighbor index would not change the result at this size, and it would make the scores harder to explain.

## Documents

One person is one document. Job records stay inside that document. A constraint such as "founder in San Francisco" or "marketer who worked at Stripe" is a property of the person, not of a single sentence.

The indexed string is the profile, the work history, education, the canonical tags, and location aliases. Aliases are written onto the document so "Bangalore" matches a query for "bengaluru" before any embedding model is involved.

Tags come from one vocabulary, shared with the parser:

| Tag | What sets it |
| --- | --- |
| `founder`, `startup` | founder, co-founder, entrepreneur |
| `marketing` | marketing, growth marketing, demand generation, product marketing |
| `fintech` | the word fintech, or an employer in the fintech list (Stripe, Plaid, Brex, Coinbase, and the rest in `roster/facets.py`) |
| `machine learning`, `artificial intelligence` | machine learning, deep learning, artificial intelligence, or the tokens `ml` and `ai` |
| `computer vision` | computer vision, vision AI, image processing |
| `mentor`, `advisor` | mentor, advisor, angel investor, startup advisor |
| `fundraising` | fundraising, raise funding, angel investor |

Employer-based fintech tagging is deliberate. A designer who worked at Stripe carries the fintech facet even if the biography never uses the word. A marketing director at a retailer does not.

## Query understanding

The parser is a small alias table plus the employer names actually present in the directory. It is not a general language parser.

- Locations fold through a gazetteer. `sf`, `bay area`, and `san francisco` are one place. `blr`, `bangalore`, and `bengaluru` are one place.
- `founders` and `co-founder` both become the role `founder`. Hyphens are treated as spaces, so `ex-Google` is the same string as `ex Google`.
- Skills fold the same way. `ml` becomes machine learning, and the typo `vison` becomes computer vision.
- Intents fold `mentor`, `advisor`, and `mentorship` into one group, and `startup` and `fundraising` into their own groups.
- Employer aliases are short: `Google Research` and `Alphabet` count as Google. Every other employer is recognized only when its name occurs in the directory.

Words outside the vocabulary stay in the expanded query string. That string is what the embedder and the BM25 tokenizer see, so an unrecognized phrase still affects both channels.

Company matching is stricter than a biography search. A profile matches Google when the employer field contains the token, or when a headline, title, or job description says "at Google", "ex Google", "from Google", or "worked at Google". The same phrases work for a multi-word employer, and the name has to land on a token boundary, so "meta" does not match "metallic". A case note that mentions Google and nothing else does not take the company feature.

## Dense channel

Cosine similarity is rescaled with `(cosine + 1) / 2` so it sits in `[0, 1]`. Magnitude is not a feature. Vectors of different widths score as zero.

Two providers implement the same `encode(texts, input_type=...)` method.

`hashing-v1-256` is the default. It hashes tokens and adjacent token pairs into 256 signed buckets and L2-normalizes the result. It does not download a model and it does not change between machines. It is a lexical encoder: two profiles score highly when they share words, not when they paraphrase each other.

`openrouter` calls a hosted embedding model. Document text is encoded as `search_document` and the query as `search_query`. The request includes `input_type` only for model prefixes that use separate encoders for the two sides (`cohere/`, `voyage/`, `nvidia/`, and `intfloat/`). An OpenAI-compatible endpoint can reject an unknown field, so `openai/text-embedding-3-small` does not receive it. Set `OPENROUTER_SEND_INPUT_TYPE` to `true` or `false` to force the choice, or leave it at `auto`. Set `OPENROUTER_EMBEDDING_MODEL` to switch models. Responses are cached on disk by model name and document text.

With the hashing embedder, the dense channel and BM25 are correlated. Both reward shared tokens. The dense weight is still useful as a smoothed overlap signal, but it is not a second opinion about meaning. A hosted embedding model is what makes the dense channel complementary to BM25. The facet layer does not depend on which of the two you pick.

## Lexical channel

BM25 uses `k1 = 1.5` and `b = 0.75`. Document and query tokens pass through the same stopword list, so "people who worked at Google" is scored on `worked` and `google` rather than on `who` and `at`. Repeated query tokens count once. IDF uses the non-negative form `log(1 + (N - df + 0.5) / (df + 0.5))`, so a term that appears in every document does not go negative and flip the ranking.

Raw BM25 values are min-max normalized inside the query. The best lexical profile scores 1, the worst scores 0, and a query that matches every profile equally contributes nothing. That normalized value is what `lexical:` in the evidence means. It is not a probability.

## Facet channel

Facets are fixed weights, not a learned ranker. There are not enough labeled queries here to fit one honestly.

| Feature | Weight | When it fires |
| --- | --- | --- |
| location | 0.12 | the profile's location is in the query's gazetteer group |
| company | 0.14 | an employer or employment phrase matches |
| role `founder` | 0.12 | the profile is tagged founder |
| skill group | 0.10 each | machine learning, computer vision, fintech, marketing |
| intent group | 0.08 each | mentor, startup, fundraising |
| completeness | 0.10 | every requested skill group and every requested intent group matches |

Skill and intent aliases collapse before the weight is applied. A query that says both `mentor` and `advisor` does not pay the mentor weight twice. Completeness is withheld unless the query asked for at least one skill and one intent; a pure company query should not receive a bonus for having no skills to miss.

## Fusion

```text
score = clamp(0.55 * dense + 0.20 * lexical + facet weights, 0, 1)
```

Sorting uses the sum before the clamp, then `actor_id`. The clamp only keeps a published score inside `[0, 1]`. On the demo queries the facet bonus is at most a few tenths, so the 0.55 and 0.20 channel weights leave those hits below the cap instead of tying at 1.

Evidence is the explanation of that sum, in order: unweighted dense similarity, normalized BM25, then the facet keys that fired. Debug output adds the person's name and headline. The id in the result is `{platform}:{platform_id}` from the identity flagged `is_primary`.

Channel ablations zero these coefficients independently. `dense_only`, `lexical_only`, `dense_lexical`, `facets_only`, and `hybrid` are the presets in `roster/evaluate.py`. The measured comparison is in [evaluation.md](evaluation.md).

## What is intentionally absent

There is no cross-encoder and no chat reranker. Either would add a model call to every query and, on a directory this size, would be harder to debug than a facet that is either present or not.

There is no vector database. The embedding cache is a JSON file keyed by the model name and the document text. Swapping the scan for an approximate index later means replacing `HybridRetriever._rank`'s cosine loop, not the parser or the facet weights.

There is no learned weight vector. The constants in `roster/ranker.py` and `roster/features.py` are the model. Change them in those modules so the README, the architecture note, and the code cannot drift apart quietly.
