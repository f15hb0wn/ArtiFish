"""Declarative answer checks that need no judge model.

A prompt lists checks as plain objects, for example
``{"type": "contains", "value": ["T1110", "brute"], "match": "any"}``. They are
validated when the prompt file is loaded, so a bad regular expression stops the
run before any tokens are spent. Every check returns 0..1; the prompt's score is
the weighted mean and it passes only when every check passes.

Checks always see the final answer, never the reasoning trace: a model that
considers the right option and then answers wrongly must not get credit.

Regular expressions come from the prompt author and run without a timeout, so
avoid nested quantifiers such as ``(a+)+``.
"""

from __future__ import annotations

import json
import math
import re
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_FLAGS = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}

# Any language tag, or the end of one block would be read as the start of the next.
_FENCE = re.compile(r"```[\w+-]*[ \t]*\r?\n(.*?)```", re.DOTALL)

# Models freely write "can\u2019t" and "brute\u2011force"; authors type ASCII.
_TYPOGRAPHY = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-", "\u2011": "-"}
)

# Skips digits that are part of an identifier (T1110), an address or a version.
_NUMBER = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\.?\d|,\d{3})",
    re.ASCII,
)

# "Answer: A brute force attack" is a sentence, not a choice of option A, so a
# letter followed by an ordinary word does not count.
_LETTER_END = r"(?![\w'])(?![ \t]+(?!because\b|since\b|as\b|is\b|and\b|but\b|with\b)[a-z])"
_CHOICE_PATTERNS = (
    # "Answer: B", "the correct answer is (B)", "the best option is B"
    re.compile(
        r"(?i:\b(?:answer\W{0,6}(?:is\b|would be\b)?|(?:option|choice)\s+(?:is|would be)\b))"
        rf"\W{{0,6}}(?i:(?:option|choice)\W{{1,4}})?([A-Z]){_LETTER_END}"
    ),
    re.compile(r"\\boxed\{\W*([A-Z])\W*\}"),
    # "B", "**B**", "(B) text", "B. text", "B - text"; not the path "C:\Windows"
    re.compile(r"(?m)^\W{0,4}([A-Z])(?:\W*$|[).]|:(?!\\)|\*\*|\s+[-\u2013\u2014]\s)"),
    re.compile(rf"(?i:\b(?:option|choice))\W{{0,4}}([A-Z]){_LETTER_END}"),
)


class _Check(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    name: str | None = Field(default=None, description="Label used in reports.")
    weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)

    @property
    def label(self) -> str:
        return self.name or self.type

    @abstractmethod
    def score(self, answer: str) -> float:
        """How well ``answer`` satisfies this check, from 0 to 1."""


class Exact(_Check):
    type: Literal["exact"]
    value: str
    case_sensitive: bool = False

    def score(self, answer: str) -> float:
        got, want = (_plain(v.strip(), self.case_sensitive) for v in (answer, self.value))
        return float(got == want)


class _Substrings(_Check):
    value: str | Annotated[list[str], Field(min_length=1)]
    case_sensitive: bool = False

    @field_validator("value")
    @classmethod
    def _not_empty(cls, value: str | list[str]) -> str | list[str]:
        # An empty string is in every answer, which would make the check a no-op.
        if any(not v for v in ([value] if isinstance(value, str) else value)):
            raise ValueError("must not be an empty string")
        return value

    def _found(self, answer: str) -> list[bool]:
        wanted = [self.value] if isinstance(self.value, str) else self.value
        answer = _plain(answer, self.case_sensitive)
        return [_plain(w, self.case_sensitive) in answer for w in wanted]


class Contains(_Substrings):
    """All listed strings (partial credit for some), or any one of them."""

    type: Literal["contains"]
    match: Literal["all", "any"] = "all"

    def score(self, answer: str) -> float:
        found = self._found(answer)
        return float(any(found)) if self.match == "any" else sum(found) / len(found)


class NotContains(_Substrings):
    type: Literal["not_contains"]

    def score(self, answer: str) -> float:
        return float(not any(self._found(answer)))


class Regex(_Check):
    """``re.search``. ``flags`` is any of ``i`` (default), ``m`` and ``s``."""

    type: Literal["regex"]
    pattern: str = Field(min_length=1)
    flags: str = Field(default="i", pattern=r"^[ims]*$")

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except (re.error, OverflowError, RecursionError) as exc:
            raise ValueError(f"invalid regular expression {value!r}: {exc}") from exc
        return value

    def score(self, answer: str) -> float:
        flags = 0
        for letter in self.flags:
            flags |= _FLAGS[letter]
        return float(re.search(self.pattern, answer, flags) is not None)


class JsonValid(_Check):
    """The answer is a JSON object or array, bare or in a fenced block."""

    type: Literal["json_valid"]

    def score(self, answer: str) -> float:
        return float(extract_json(answer) is not None)


class JsonFields(_Check):
    """The answer's JSON object contains ``fields``; extra keys are allowed."""

    type: Literal["json_fields"]
    fields: dict[str, Any] = Field(min_length=1)

    def score(self, answer: str) -> float:
        got = extract_json(answer)
        if not isinstance(got, dict):
            return 0.0
        hits = [k in got and _is_subset(v, got[k]) for k, v in self.fields.items()]
        return sum(hits) / len(hits)


class Numeric(_Check):
    """The *last* number in the answer, which is where a conclusion sits."""

    type: Literal["numeric"]
    value: float = Field(allow_inf_nan=False)
    tolerance: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    def score(self, answer: str) -> float:
        found = _NUMBER.findall(answer.replace("\N{MINUS SIGN}", "-"))
        if not found:
            return 0.0
        error = abs(float(found[-1].replace(",", "")) - self.value)
        return float(error <= self.tolerance or math.isclose(error, self.tolerance, abs_tol=1e-9))


class Choice(_Check):
    """The option letter the answer settles on in a multiple-choice question."""

    type: Literal["choice"]
    value: str = Field(pattern=r"^[A-Z]$")
    options: str = Field(default="ABCD", pattern=r"^[A-Z]{2,26}$")

    def score(self, answer: str) -> float:
        return float(extract_choice(answer, self.options + self.value) == self.value)


class MaxWords(_Check):
    type: Literal["max_words"]
    value: int = Field(ge=1)

    def score(self, answer: str) -> float:
        return float(len(answer.split()) <= self.value)


Check = Annotated[
    Exact | Contains | NotContains | Regex | JsonValid | JsonFields | Numeric | Choice | MaxWords,
    Field(discriminator="type"),
]


@dataclass(frozen=True, slots=True)
class ChecksResult:
    score: float
    passed: bool
    checks: tuple[dict[str, Any], ...]


def run_checks(checks: Sequence[_Check], answer: str) -> ChecksResult:
    """Score ``answer`` against every check. ``checks`` must not be empty."""
    scores = [check.score(answer) for check in checks]
    total = math.fsum(c.weight for c in checks)
    return ChecksResult(
        score=min(
            1.0, math.fsum(c.weight * s for c, s in zip(checks, scores, strict=True)) / total
        ),
        passed=all(s >= 1.0 for s in scores),
        checks=tuple(
            {"check": c.label, "score": round(s, 6), "passed": s >= 1.0}
            for c, s in zip(checks, scores, strict=True)
        ),
    )


def extract_json(answer: str) -> dict[str, Any] | list[Any] | None:
    """The object or array an answer consists of, or its last fenced one."""
    for text in (answer, *reversed(_FENCE.findall(answer))):
        try:
            value = json.loads(text, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, (dict, list)):
            return value
    return None


def extract_choice(answer: str, options: str = "ABCD") -> str | None:
    """The chosen letter, or ``None`` when the answer never commits to one.

    An explicit "answer is X" beats a bare option letter, and the last such
    statement wins because models sometimes correct themselves.
    """
    text = answer.strip()
    if len(text) == 1:
        text = text.upper()
    found: list[list[str]] = [
        [letter for letter in pattern.findall(text) if letter in options]
        for pattern in _CHOICE_PATTERNS
    ]
    answer_is, boxed, line_start, option = found
    if explicit := answer_is or boxed:
        return explicit[-1]
    # Without that, several letters mean the model listed the options instead.
    for letters in (line_start, option):
        if letters:
            return letters[0] if len(set(letters)) == 1 else None
    return None


def _plain(text: str, case_sensitive: bool) -> str:
    text = text.translate(_TYPOGRAPHY)
    return text if case_sensitive else text.casefold()


def _is_subset(want: Any, got: Any) -> bool:
    if isinstance(want, dict):
        return isinstance(got, dict) and all(
            k in got and _is_subset(v, got[k]) for k, v in want.items()
        )
    # Python considers True == 1, JSON does not.
    if isinstance(want, bool) or isinstance(got, bool):
        return want is got
    return bool(want == got)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")
