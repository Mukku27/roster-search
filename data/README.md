# Directory data

`profiles.json` is a fictional professional directory used to run and test retrieval locally. The people, employers, and biographies are invented. Replace the file with your own export if you want to search a different population; keep the same top-level shape.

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

The stable person id is `{platform}:{platform_id}` from the identity marked `is_primary`.

`queries.csv` holds the demo queries. The first row is the column name `queries`.

`labels.json` is the regression set for those queries. A person is relevant when they satisfy every constraint on the query. The ids are the profiles in this directory that meet that bar. Partial matches are left out on purpose: marketing without fintech, a Google mention without employment, computer vision without mentorship.

Do not put contact details, private file URLs, or access keys in a directory you commit.
