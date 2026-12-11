# Evaluation

`python -m roster eval` ranks every query in `data/labels.json` and writes `outputs/eval_report.json`. The checked-in report is the default configuration: the hashing embedder, BM25, and the facet weights in `roster/features.py`. The same file stores the channel ablation below. It does not call a hosted model. A hosted embedding changes the dense channel, so its numbers have to be regenerated with `--embedder openrouter` and are not stored here.

## What a label means

A profile is relevant when it satisfies every constraint on the query. Constraints are location, company, role, skill, and intent, using the same matchers the ranker uses for those facets. The id list is not a graded judgment and it is not a sample of preferences. It is the set of profiles in the fictional directory that meet the bar.

Partial matches are labeled irrelevant. Examples that the ranker has to keep out of the top three:

- a San Francisco engineer who is not a founder
- a founder in Bengaluru or New York
- a biography that mentions Google without a Google job
- a marketer outside fintech, and a fintech engineer who does not do marketing
- a computer-vision engineer who does not mentor, and a startup mentor with no computer-vision work
- a fundraising lead who is not an advisor

`tests/test_evaluate.py` checks that the id list is exactly the set of profiles matching every constraint. Adding a person who meets a query's constraints without updating the label fails that test.

## Metrics

All of these are macro-averages over the eight queries. The cutoff in the label file is 3. Recall@5 is reported beside it because several queries have more than three relevant people.

| Metric | Definition | Default result |
| --- | --- | ---: |
| Precision@3 | fraction of the top 3 that are labeled relevant | 1.000 |
| Recall@3 | fraction of labeled people found in the top 3 | 0.8875 |
| Recall@5 | fraction of labeled people found in the top 5 | 1.000 |
| MRR | reciprocal rank of the first labeled person | 1.000 |
| nDCG@3 | binary nDCG at 3 | 1.000 |
| Constraint hit rate@3 | mean, over constraints and then over queries, of the fraction of the top 3 that satisfy the constraint | 1.000 |

Recall@3 is 0.75 for the Google query and the fintech-marketing query (3 of 4), and 0.60 for the Bengaluru machine-learning query (3 of 5). The other five queries have three relevant people and recall 1. The missing people are at ranks 4 and 5, which is why recall@5 is 1.

nDCG@3 does not add information once precision@3 is 1 and every query has at least three relevant people. Binary gain at the top three is then identical to the ideal ranking. Recall@5 is the metric that drops if a labeled person is sorted behind a near miss.

## How to read the table

The directory and the queries were written together. Each query has an obvious relevant set and an obvious distractor, and the facet weights were checked against that set. Perfect precision on these eight queries is a regression result. It says a change to parsing, fusion, or the directory did not break the cases the project already cares about. It is not an estimate of how the ranker behaves on a query that was not used while building it.

Eight queries is also too small to fit a learned weight vector and then quote the same queries back as accuracy. The weights stay in code, in `roster/ranker.py` and `roster/features.py`, for that reason.

## Channel ablation

`roster eval` scores five weightings of the same ranker and stores the macro metrics under `ablations`. `roster eval --ablation` prints the table. The presets are in `roster/evaluate.py`. `hybrid` is the default ranker.

| Configuration | Dense | Lexical | Facets | Precision@3 | Recall@3 | Recall@5 | MRR | nDCG@3 | Constraint hit rate@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense_only | 1 | 0 | 0 | 0.7917 | 0.6896 | 0.8854 | 0.8750 | 0.7716 | 0.8681 |
| lexical_only | 0 | 1 | 0 | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |
| dense_lexical | 0.55 | 0.20 | 0 | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |
| facets_only | 0 | 0 | 1 | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid | 0.55 | 0.20 | 1 | 1.000 | 0.8875 | 1.000 | 1.000 | 1.000 | 1.000 |

`dense_only` is the hashing embedder with BM25 and the facet weights turned off. Precision@3 falls to 0.7917 and recall@5 to 0.8854. Shared tokens are not enough: a near miss outranks a labeled person, and an MRR of 0.875 means the first result is not relevant on every query.

`lexical_only`, `dense_lexical`, `facets_only`, and `hybrid` match on every macro metric. Recall@3 stays 0.8875 for the same reason as the default table: three queries have more than three relevant people, and those people are still inside the top five. BM25 by itself already keeps the labeled set ahead of the near misses at these cutoffs. The facet channel does too. That follows from the label rule. A relevant profile satisfies every constraint, and those constraints are the facet matchers, so a profile that misses one sorts behind the profiles that hit all of them.

`hybrid` matches `evaluate_retriever` with the default weights, so the published coefficients keep the separation BM25 and the facets already have. They do not raise precision or recall any further on these eight queries. The ablation guards two regressions: the hashing channel remains the weak one, and neither BM25 nor the facets start ranking a near miss ahead of a labeled person. It is not evidence that 0.55 / 0.20 / facets beats BM25 alone, and it says nothing about a hosted embedding model. `--embedder openrouter` is the run that would show whether a semantic dense channel disagrees with BM25.

The test suite requires hybrid precision@3 and recall@5 to stay at least as high as `dense_only`, `lexical_only`, and `facets_only`.

Regenerate the report after a ranking change:

```bash
python -m roster eval
pytest
```

The test suite fails if the fresh report and `outputs/eval_report.json` disagree, and it fails if precision@3, MRR, nDCG@3, constraint hit rate, or recall@5 drop below the numbers above.
