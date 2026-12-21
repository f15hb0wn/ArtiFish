"""Fit a conversation into the model's context window.

Whole turns are dropped, oldest first. A message is never shortened: a model
that silently received half a log file gives a confident answer about the
wrong half.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from artifish.errors import DataError

ChatMessage = Mapping[str, str]
CountTokens = Callable[[Sequence[ChatMessage]], int]

_RUNS = re.compile(r"[A-Za-z]+|\s+|[^\x00-\x7f]+|.", re.DOTALL)
_LONGEST_WORD = 20
_MESSAGE_OVERHEAD = 8  # role markers and separators added by the chat template


class ContextOverflowError(DataError):
    """The latest message does not fit even with no history."""


@dataclass(frozen=True, slots=True)
class FittedPrompt:
    messages: list[ChatMessage]
    dropped_turns: int


def fit_history(
    system: str,
    turns: Sequence[tuple[str, str]],
    latest: str,
    *,
    count: CountTokens,
    budget: int,
) -> FittedPrompt:
    """Keep the system prompt, ``latest`` and as many recent ``turns`` as fit."""
    head = [{"role": "system", "content": system}] if system.strip() else []
    tail = [{"role": "user", "content": latest}]
    needed = 0
    for start in range(len(turns) + 1):
        middle = [
            message
            for question, answer in turns[start:]
            for message in (
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            )
        ]
        messages: list[ChatMessage] = [*head, *middle, *tail]
        needed = count(messages)
        if needed <= budget:
            return FittedPrompt(messages, dropped_turns=start)
    raise ContextOverflowError(
        f"this message needs about {needed} tokens and only {budget} are available; "
        "shorten it, lower model.max_new_tokens, or raise model.max_context_tokens "
        "if the model supports a longer context"
    )


def estimate_tokens(messages: Sequence[ChatMessage]) -> int:
    """Estimate prompt size without a tokenizer, erring on the high side.

    Four characters per token holds for prose but badly undercounts logs, where
    each digit and symbol is often its own token and long letter runs are
    base64 rather than words.
    """
    return sum(_MESSAGE_OVERHEAD + _estimate_text(m.get("content", "")) for m in messages)


def _estimate_text(text: str) -> int:
    total = 0
    for run in _RUNS.findall(text):
        if run[0].isspace():
            # A single space joins the next word's token.
            total += 0 if run == " " else math.ceil(len(run) / 4)
        elif not run.isascii():
            total += math.ceil(len(run.encode("utf-8", "replace")) / 2)
        elif run.isalpha():
            total += 1 + (len(run) // 4 if len(run) <= _LONGEST_WORD else math.ceil(len(run) / 1.5))
        else:
            total += 1
    return total
