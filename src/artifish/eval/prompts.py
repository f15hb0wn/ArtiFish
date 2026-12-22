"""Load the evaluation prompt set and pick deterministic subsets of it."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from artifish.errors import ConfigError, DataError
from artifish.eval.checks import Check
from artifish.fsio import read_jsonl, sha256_text

_MAX_PROBLEMS = 10


class _Message(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)  # tool_calls, name, tool_call_id

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class EvalPrompt(BaseModel):
    """One question. ``checks`` and ``reference`` decide how it is scored."""

    # Forbidding unknown keys turns a typo such as "check" into an error rather
    # than a prompt that is silently scored some other way.
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    messages: tuple[_Message, ...] = Field(min_length=1)
    checks: tuple[Check, ...] = ()
    reference: str | None = None

    @field_validator("messages")
    @classmethod
    def _awaits_an_answer(cls, value: tuple[_Message, ...]) -> tuple[_Message, ...]:
        if value[-1].role not in ("user", "tool"):
            raise ValueError("the last message must be from the user or a tool")
        return value

    @property
    def wants_judge(self) -> bool:
        """Open-ended prompts: those with a reference answer, or with no checks."""
        return self.reference is not None or not self.checks

    def request_messages(self) -> list[dict[str, Any]]:
        return [m.model_dump() for m in self.messages]

    def digest(self) -> str:
        """Identifies the question *and* how it is scored; both affect a comparison."""
        body = self.model_dump(mode="json", exclude={"id"}, exclude_defaults=True)
        return sha256_text(json.dumps(body, sort_keys=True, ensure_ascii=False))


def load_prompts(path: Path | str) -> list[EvalPrompt]:
    """Read and validate a prompt file, reporting several problems at once."""
    prompts: list[EvalPrompt] = []
    problems: list[str] = []
    seen: set[str] = set()
    for number, row in enumerate(read_jsonl(path), start=1):
        name = row.get("id") or f"prompt {number}"
        try:
            prompt = EvalPrompt.model_validate(row)
        except ValidationError as exc:
            problems.extend(
                f"{name}: {'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                for e in exc.errors(include_input=False, include_url=False)
            )
            continue
        if prompt.id in seen:
            problems.append(f"{name}: duplicate id")
        seen.add(prompt.id)
        prompts.append(prompt)
    if problems:
        more = len(problems) - _MAX_PROBLEMS
        shown = problems[:_MAX_PROBLEMS] + ([f"... and {more} more"] if more > 0 else [])
        raise DataError(f"{path}: invalid prompts:\n  " + "\n  ".join(shown))
    if not prompts:
        raise DataError(f"{path}: no prompts")
    return prompts


def stratified_subset(prompts: Sequence[EvalPrompt], limit: int) -> list[EvalPrompt]:
    """At most ``limit`` prompts with every category represented proportionally.

    The choice depends only on the ids, not on file order or a random state, so
    two models evaluated with the same limit always see the same questions.
    """
    if limit >= len(prompts):
        return list(prompts)
    groups: dict[str, list[EvalPrompt]] = defaultdict(list)
    for prompt in prompts:
        groups[prompt.category].append(prompt)
    if limit < len(groups):
        raise ConfigError(
            f"a limit of {limit} cannot cover {len(groups)} categories; use at least {len(groups)}"
        )
    share = {name: len(group) * limit / len(prompts) for name, group in groups.items()}
    quota = dict.fromkeys(sorted(groups), 1)
    for _ in range(limit - len(groups)):
        open_groups = [name for name in quota if quota[name] < len(groups[name])]
        quota[max(open_groups, key=lambda name: share[name] - quota[name])] += 1
    chosen = {
        prompt.id
        for name, group in groups.items()
        for prompt in sorted(group, key=lambda p: sha256_text(p.id))[: quota[name]]
    }
    return [p for p in prompts if p.id in chosen]
