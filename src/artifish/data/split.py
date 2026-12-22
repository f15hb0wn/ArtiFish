"""Split a dataset into training and evaluation parts without leakage.

Rows that share information move together: nearly identical prompts, an
identical first user turn, and rows built from the same source record (equal
``meta.source``). A random split separates them and then rewards memorisation.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from artifish.data.dedup import DEFAULT_THRESHOLD, similar_prompts
from artifish.data.schema import Example, family_of
from artifish.errors import ConfigError, DataError

DEFAULT_EVAL_FRACTION = 0.1


@dataclass(frozen=True)
class SplitResult:
    train: list[Example]
    evaluation: list[Example]
    groups: int
    #: Families with nothing in the evaluation part, being too small or too alike.
    not_evaluated: list[str]


def split(
    examples: Sequence[Example],
    *,
    eval_fraction: float = DEFAULT_EVAL_FRACTION,
    threshold: float = DEFAULT_THRESHOLD,
    seed: int = 0,
) -> SplitResult:
    """Move whole groups to the evaluation part until each family has its share."""
    if not 0 < eval_fraction <= 0.5:
        raise ConfigError(
            f"the evaluation fraction must be above 0 and at most 0.5: {eval_fraction}"
        )
    groups = leakage_groups(examples, threshold=threshold)
    sizes = Counter(family_of(e) for e in examples)
    wanted = {family: eval_fraction * count for family, count in sizes.items()}
    random.Random(seed).shuffle(groups)  # noqa: S311
    chosen: set[int] = set()
    for group in groups:
        members = Counter(family_of(examples[i]) for i in group)
        # Taking a group helps if it brings the families closer to their targets
        # than leaving it: the squared distances must shrink in total.
        if sum(n * (2 * wanted[family] - n) for family, n in members.items()) > 0:
            chosen.update(group)
            for family, n in members.items():
                wanted[family] -= n
    if not chosen:
        raise DataError(
            f"cannot set aside {eval_fraction:g} of {len(examples)} examples: they form "
            f"{len(groups)} group(s) of related rows and each is too large to move. Add more "
            "varied data or raise the evaluation fraction"
        )
    evaluation = [e for i, e in enumerate(examples) if i in chosen]
    return SplitResult(
        train=[e for i, e in enumerate(examples) if i not in chosen],
        evaluation=evaluation,
        groups=len(groups),
        not_evaluated=sorted(sizes.keys() - {family_of(e) for e in evaluation}),
    )


def leakage_groups(
    examples: Sequence[Example], *, threshold: float = DEFAULT_THRESHOLD
) -> list[list[int]]:
    """Indexes of rows that must stay on the same side, ordered by first row."""
    parent = list(range(len(examples)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        low, high = sorted((find(a), find(b)))
        parent[high] = low

    first: dict[tuple[str, str], int] = {}
    for index, example in enumerate(examples):
        for key in _links(example):
            union(first.setdefault(key, index), index)
    for a, b in similar_prompts(examples, threshold=threshold):
        union(a, b)
    groups: dict[int, list[int]] = {}
    for index in range(len(examples)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def _links(example: Example) -> list[tuple[str, str]]:
    opening = next((m["content"] for m in example["messages"] if m["role"] == "user"), "")
    links = [("prompt", " ".join(opening.lower().split()))]
    source = (example.get("meta") or {}).get("source")
    if isinstance(source, str) and source:
        links.append(("source", source))
    return links
