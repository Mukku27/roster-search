# Directory data

This directory is the corpus Roster ships with. The people, employers, and biographies are fictional. There are 38 profiles. Replace `profiles.json` to search a different population, and keep the same top-level shape.

| File | Role |
| --- | --- |
| `profiles.json` | One JSON object per person |
| `queries.csv` | The eight demo queries. The header cell is `queries` |
| `labels.json` | The regression set for those queries. See [evaluation](../docs/evaluation.md) |

The stable person id is `{platform}:{platform_id}` from the identity marked `is_primary`. A person is relevant to a labeled query when they satisfy every constraint on that query. Partial matches are left out on purpose: marketing without fintech, a Google mention without employment, computer vision without mentorship. Adding a person who meets a query's constraints without updating `labels.json` fails `tests/test_evaluate.py`.

Keep contact details, private file URLs, and access keys out of any directory you commit.

## Profile shape

```json
{
  "actor_type": "PERSON",
  "platform_identities": [
    {"platform": "directory", "platform_id": "maya-kapoor", "is_primary": true}
  ],
  "profile": {
    "name": "Maya Kapoor",
    "headline": "Founder at Northwind Health | San Francisco",
    "bio": "Short biography.",
    "location": "San Francisco, California, United States"
  },
  "professional": {
    "current_position": {"title": "Founder", "company": "Northwind Health"},
    "work_experience": [
      {
        "title": "Founder",
        "company_name": "Northwind Health",
        "location": "San Francisco, California",
        "description": "What they did in the role."
      }
    ],
    "education": [
      {"school": "Example University", "degree": "BS", "field_of_study": "Computer Science"}
    ]
  }
}
```
