"""Find exact and near-duplicate examples.

Duplicates make a model memorise a few rows and, when they land on both sides
of a train/eval split, make its evaluation meaningless.

MinHash signatures cut into bands propose candidate pairs without comparing
every row to every other; each candidate is then checked with the true Jaccard
similarity of its word shingles, so the sketch can miss a pair (about one in
26,000 of those right at the default threshold) but never invent one.

System turns are left out: a shared system prompt would make all rows alike.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from artifish.data.schema import Example
from artifish.errors import ConfigError

DEFAULT_THRESHOLD = 0.85

_SHINGLE_WORDS = 3
_HASHES = 256
_PRIME = 4_294_967_311  # the first prime above 2**32
_MAX_MISS = 0.001

# Addresses, paths and times stay whole. Punctuation counts, because "a + b" and
# "a - b" are different answers when the data is code.
_WORD = re.compile(r"\w+(?:[.:@/-]\w+)*|[^\w\s]")

_random = random.Random(20_240_801)  # noqa: S311 - fixed, so that every process agrees
_PERMUTATIONS = tuple(
    (_random.randrange(1, 2**32), _random.randrange(2**32)) for _ in range(_HASHES)
)

Shingles = frozenset[str]


@dataclass(frozen=True)
class DedupResult:
    kept: list[Example]
    exact: int
    near: int
    #: (index of the dropped row, index of the row that was kept instead)
    dropped: list[tuple[int, int]]


@dataclass(frozen=True)
class _Row:
    """Shingles of what was asked and what was answered.

    They are compared separately. Otherwise a short answer drowns in a long
    prompt, and "malicious" and "benign" verdicts on one log would be merged.
    """

    prompt: Shingles
    answer: Shingles

    def similar(self, other: _Row, threshold: float) -> bool:
        return _similar(self.prompt, other.prompt, threshold) and _similar(
            self.answer, other.answer, threshold
        )


def dedup(examples: Sequence[Example], *, threshold: float = DEFAULT_THRESHOLD) -> DedupResult:
    """Keep the first of every set of alike examples, in the original order."""
    index = _Index(threshold)
    seen: dict[str, int] = {}
    kept: list[Example] = []
    dropped: list[tuple[int, int]] = []
    exact = 0
    for number, example in enumerate(examples):
        key = _exact_key(example)
        if key in seen:
            exact += 1
            dropped.append((number, seen[key]))
            continue
        original = next(index.matches(row := _row(example)), None)
        if original is None:
            index.add(number, row)
            kept.append(example)
            original = number
        else:
            dropped.append((number, original))
        seen[key] = original
    return DedupResult(kept, exact, len(dropped) - exact, dropped)


def similar_prompts(
    examples: Sequence[Example], *, threshold: float = DEFAULT_THRESHOLD
) -> Iterator[tuple[int, int]]:
    """Pairs of rows that ask nearly the same thing, whatever the answers.

    The pairs connect every group of alike prompts but do not list each
    combination within one.
    """
    index = _Index(threshold)
    first: dict[Shingles, int] = {}
    for number, example in enumerate(examples):
        row = _Row(_row(example).prompt, frozenset())
        if row.prompt in first:
            yield first[row.prompt], number
            continue
        first[row.prompt] = number
        for other in index.matches(row):
            yield other, number
        index.add(number, row)


class _Index:
    """Locality-sensitive hashing over the rows added so far."""

    def __init__(self, threshold: float) -> None:
        if not 0 < threshold <= 1:
            raise ConfigError(
                f"the similarity threshold must be above 0 and at most 1: {threshold}"
            )
        self._threshold = threshold
        self._band = _band_size(threshold)
        self._buckets: dict[tuple[int, ...], list[int]] = {}
        self._rows: dict[int, _Row] = {}
        self._pending: tuple[_Row, list[tuple[int, ...]]] | None = None

    def add(self, number: int, row: _Row) -> None:
        self._rows[number] = row
        for band in self._bands(row):
            self._buckets.setdefault(band, []).append(number)

    def matches(self, row: _Row) -> Iterator[int]:
        """Earlier rows that are truly similar, oldest first."""
        candidates = {n for band in self._bands(row) for n in self._buckets.get(band, ())}
        for number in sorted(candidates):
            if row.similar(self._rows[number], self._threshold):
                yield number

    def _bands(self, row: _Row) -> list[tuple[int, ...]]:
        # A row is looked up and then added, so its signature is needed twice.
        if self._pending is None or self._pending[0] is not row:
            signature = _signature(row)
            size = self._band
            bands = [(i, *signature[i : i + size]) for i in range(0, _HASHES, size)]
            self._pending = (row, bands)
        return self._pending[1]


def _band_size(threshold: float) -> int:
    """The most selective banding that still finds pairs right at the threshold."""
    for size in (32, 16, 8, 4, 2):
        if (1 - threshold**size) ** (_HASHES // size) <= _MAX_MISS:
            return size
    return 1


def _signature(row: _Row) -> list[int]:
    # Marking the side keeps the two sets apart. If both sides reach the threshold
    # then so does their union, hence no true pair is lost by hashing them together.
    marked = [f"p{s}" for s in row.prompt] + [f"a{s}" for s in row.answer]
    hashes = [_hash(s) for s in marked] or [0]
    return [min([(a * h + b) % _PRIME for h in hashes]) for a, b in _PERMUTATIONS]


def _hash(text: str) -> int:
    # The built-in hash() differs between processes.
    digest = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=4).digest()
    return int.from_bytes(digest)


def _row(example: Example) -> _Row:
    prompt: list[str] = []
    answer: list[str] = []
    for turn in _turns(example):
        (answer if turn[0] == "assistant" else prompt).extend(turn[1:])
    return _Row(_shingles("\n".join(prompt)), _shingles("\n".join(answer)))


def _turns(example: Example) -> list[tuple[str, str, str]]:
    """(role, text, tool calls) of every turn except the system prompt."""
    return [
        (m["role"], m.get("content") or "", _canonical(m.get("tool_calls")))
        for m in example["messages"]
        if m["role"] != "system"
    ]


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True) if value else ""


def _exact_key(example: Example) -> str:
    turns = [(role, " ".join(text.split()), calls) for role, text, calls in _turns(example)]
    return hashlib.sha256(json.dumps(turns).encode("utf-8")).hexdigest()


def _shingles(text: str) -> Shingles:
    words = _WORD.findall(text.lower())
    last = max(1, len(words) - _SHINGLE_WORDS + 1)
    return frozenset(" ".join(words[i : i + _SHINGLE_WORDS]) for i in range(last))


def _similar(a: Shingles, b: Shingles, threshold: float) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < threshold * max(len(a), len(b)):
        return False  # the sizes alone rule it out
    common = len(a & b)
    return common >= threshold * (len(a) + len(b) - common)
