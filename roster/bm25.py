"""Okapi BM25 over tokenized profile text.

The index is in memory. At the size of the checked-in directory that is the
whole retrieval structure; the same scores are what an inverted index would
return for these tokens.
"""

from __future__ import annotations

import math


class BM25Index:
    def __init__(self, documents: list[list[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 >= 0 and b in [0, 1].")
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.document_count = len(documents)
        lengths = [len(document) for document in documents]
        self.average_length = sum(lengths) / self.document_count if self.document_count else 0.0
        self.term_frequencies: list[dict[str, int]] = []
        self.document_frequency: dict[str, int] = {}
        for document in documents:
            frequencies: dict[str, int] = {}
            for token in document:
                frequencies[token] = frequencies.get(token, 0) + 1
            self.term_frequencies.append(frequencies)
            for token in frequencies:
                self.document_frequency[token] = self.document_frequency.get(token, 0) + 1

    def idf(self, token: str) -> float:
        """Smooth IDF that stays non-negative when a token is in every document."""

        document_frequency = self.document_frequency.get(token, 0)
        numerator = self.document_count - document_frequency + 0.5
        denominator = document_frequency + 0.5
        return math.log(1.0 + numerator / denominator)

    def scores(self, query_tokens: list[str]) -> list[float]:
        totals = [0.0] * self.document_count
        if self.document_count == 0 or self.average_length == 0.0:
            return totals
        for token in dict.fromkeys(query_tokens):
            idf = self.idf(token)
            if idf == 0.0:
                continue
            for index, frequencies in enumerate(self.term_frequencies):
                frequency = frequencies.get(token, 0)
                if frequency == 0:
                    continue
                length = len(self.documents[index])
                denominator = frequency + self.k1 * (1.0 - self.b + self.b * length / self.average_length)
                totals[index] += idf * frequency * (self.k1 + 1.0) / denominator
        return totals


def normalize_scores(scores: list[float]) -> list[float]:
    """Map a score list onto [0, 1]. A flat list carries no lexical signal."""

    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if high - low <= 1e-12:
        return [1.0 if high > 0.0 else 0.0] * len(scores)
    return [(score - low) / (high - low) for score in scores]
