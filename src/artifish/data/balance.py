"""Stop one family from dominating a dataset.

A single busy log source easily makes up most of an export, and a model tuned
on it gets better at that source and worse at everything else.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from artifish.data.schema import Example, family_of
from artifish.errors import ConfigError, DataError

DEFAULT_CAP = 0.25


@dataclass(frozen=True)
class BalanceResult:
    kept: list[Example]
    before: dict[str, int]
    after: dict[str, int]


def balance(
    examples: Sequence[Example], *, cap: float = DEFAULT_CAP, seed: int = 0
) -> BalanceResult:
    """Drop as few rows as possible so that no family exceeds ``cap`` of the result."""
    if not 0 < cap <= 1:
        raise ConfigError(f"the family cap must be above 0 and at most 1: {cap}")
    before = Counter(family_of(e) for e in examples)
    quota = _quotas(before, cap)
    rows: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        rows.setdefault(family_of(example), []).append(index)
    chosen: set[int] = set()
    for family, indexes in rows.items():
        # Seeded per family, so adding one does not reshuffle the others.
        rng = random.Random(f"{seed}:{family}")  # noqa: S311
        chosen.update(rng.sample(indexes, quota[family]))
    kept = [example for index, example in enumerate(examples) if index in chosen]
    return BalanceResult(kept, dict(sorted(before.items())), dict(sorted(quota.items())))


def _quotas(counts: Mapping[str, int], cap: float) -> dict[str, int]:
    """Rows to keep per family.

    The share is of the *result*, which shrinks as rows are dropped, so capping
    at ``cap * len(input)`` leaves the big family above its share. Wanted is the
    largest total T with sum(min(count, floor(cap * T))) >= T. That sum never
    grows when T shrinks, so repeating it from the full size stops exactly there.
    """
    share = Fraction(str(cap))  # 0.29 * 100 is 28.999... in floating point
    total = sum(counts.values())
    while True:
        quota = {family: min(n, math.floor(share * total)) for family, n in counts.items()}
        reached = sum(quota.values())
        if reached == total:
            break
        total = reached
    if counts and total == 0:
        raise DataError(_infeasible(counts, share))
    return quota


def _infeasible(counts: Mapping[str, int], share: Fraction) -> str:
    present = len(counts)
    # Rounded up: 0.33 would still be too little for three families.
    lowest = math.ceil(100 / present) / 100
    return (
        f"a family cap of {float(share):g} needs at least {math.ceil(1 / share)} families and the "
        f"dataset has {present}: add families or raise the cap to at least {lowest:.2f}"
    )
