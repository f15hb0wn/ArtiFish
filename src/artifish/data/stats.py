"""Describe a dataset before spending GPU hours on it."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from artifish.data.dedup import DEFAULT_THRESHOLD, dedup
from artifish.data.schema import Example, family_of

_FAMILIES_SHOWN = 20
_PERCENTILES = (50, 90, 99, 100)


def compute_stats(
    examples: Sequence[Example], *, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, Any]:
    """Counts, lengths in characters and duplicates, as plain JSON values."""
    families = Counter(family_of(e) for e in examples)
    messages = [m for e in examples for m in e["messages"]]
    duplicates = dedup(examples, threshold=threshold)
    return {
        "examples": len(examples),
        "families": dict(_by_size(families)),
        "largest_family_share": max(families.values(), default=0) / max(1, len(examples)),
        "roles": dict(_by_size(Counter(m["role"] for m in messages))),
        "characters": {
            "example": _percentiles([_length(e["messages"]) for e in examples]),
            "answer": _percentiles(
                [_length([m for m in e["messages"] if m["role"] == "assistant"]) for e in examples]
            ),
        },
        "duplicates": {"exact": duplicates.exact, "near": duplicates.near},
    }


def render_stats(stats: dict[str, Any]) -> str:
    """The same numbers for people."""
    total = stats["examples"]
    lines = [f"examples    {total}"]
    families = list(stats["families"].items())
    lines.append(f"families    {len(families)}")
    width = max((len(name) for name, _ in families[:_FAMILIES_SHOWN]), default=0)
    for name, count in families[:_FAMILIES_SHOWN]:
        lines.append(f"  {name:<{width}}  {count:>7}  {count / total:6.1%}")
    if len(families) > _FAMILIES_SHOWN:
        lines.append(f"  ... and {len(families) - _FAMILIES_SHOWN} smaller families")
    roles = ", ".join(f"{role} {count}" for role, count in stats["roles"].items())
    lines.append(f"turns       {roles}")
    for name, values in stats["characters"].items():
        shown = ", ".join(f"{key} {value}" for key, value in values.items())
        lines.append(f"{name + ' chars':<15} {shown}")
    duplicates = stats["duplicates"]
    lines.append(f"duplicates  exact {duplicates['exact']}, near {duplicates['near']}")
    return "\n".join(lines)


def _by_size(counts: Counter[str]) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def _length(messages: Sequence[dict[str, Any]]) -> int:
    return sum(len(m.get("content") or "") for m in messages)


def _percentiles(values: Sequence[int]) -> dict[str, int]:
    """Nearest-rank percentiles, which are always lengths that really occur."""
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "max" if p == 100 else f"p{p}": ordered[math.ceil(p / 100 * len(ordered)) - 1]
        for p in _PERCENTILES
    }
