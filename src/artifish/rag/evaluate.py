"""Measure retrieval on questions whose sources are known.

Wrong answers are often a retrieval problem, and tuning a threshold or chunk
size is far cheaper than retraining, so measure this first.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from artifish.errors import DataError
from artifish.fsio import read_jsonl
from artifish.rag.retrieve import Retriever


@dataclass(frozen=True)
class Question:
    query: str
    sources: frozenset[str]


@dataclass
class Scores:
    k: int
    queries: int = 0
    #: Mean share of the expected sources found among the top k passages.
    recall: float = 0.0
    #: Mean reciprocal rank of the first expected source, among distinct sources.
    mrr: float = 0.0
    missed: list[str] = field(default_factory=list)


def load_questions(path: Path) -> list[Question]:
    questions = []
    for number, row in enumerate(read_jsonl(path), start=1):
        query, sources = row.get("query"), row.get("sources")
        if (
            not isinstance(query, str)
            or not query.strip()
            or not isinstance(sources, list)
            or not sources
            or not all(isinstance(source, str) for source in sources)
        ):
            raise DataError(
                f'{path}: record {number}: expected {{"query": text, "sources": [paths]}}'
            )
        questions.append(Question(query, frozenset(sources)))
    if not questions:
        raise DataError(f"{path}: no questions")
    return questions


def evaluate(retriever: Retriever, questions: Iterable[Question], k: int) -> Scores:
    scores = Scores(k)
    recalls: list[float] = []
    ranks: list[float] = []
    for question in questions:
        found = list(dict.fromkeys(p.source for p in retriever.retrieve(question.query, k)))
        recalls.append(len(question.sources & set(found)) / len(question.sources))
        first = next((i for i, s in enumerate(found, start=1) if s in question.sources), None)
        ranks.append(1.0 / first if first else 0.0)
        if first is None:
            scores.missed.append(question.query)
    scores.queries = len(recalls)
    scores.recall = sum(recalls) / len(recalls)
    scores.mrr = sum(ranks) / len(ranks)
    return scores
