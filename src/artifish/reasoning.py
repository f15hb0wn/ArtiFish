"""Separate a model's reasoning trace from its answer.

Reasoning models wrap their scratch work in ``<think>...</think>``. Many chat
templates put the opening tag in the *prompt*, so the completion contains only
the closing tag. Showing that trace to users, scoring it, or feeding it back as
history are all bugs, so every caller goes through this module.
"""

from __future__ import annotations

import re

OPEN = "<think>"
CLOSE = "</think>"

_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def split_reasoning(text: str) -> tuple[str, str]:
    """Return ``(reasoning, answer)``.

    Handles a complete block, a closing tag without its opening tag, and an
    unterminated block (generation hit its token limit while still thinking,
    in which case the answer is empty).
    """
    reasoning = [m.group(0)[len(OPEN) : -len(CLOSE)].strip() for m in _BLOCK.finditer(text)]
    rest = _BLOCK.sub("", text)
    if CLOSE in rest:
        head, _, rest = rest.rpartition(CLOSE)
        reasoning.insert(0, head.replace(CLOSE, "").strip())
    if OPEN in rest:
        rest, _, tail = rest.partition(OPEN)
        reasoning.append(tail.strip())
    return "\n".join(r for r in reasoning if r), rest.strip()


class ReasoningFilter:
    """Streaming counterpart of :func:`split_reasoning`.

    Feed deltas as they arrive; ``feed`` returns only answer text. Tags may be
    split across any number of deltas. Pass ``primed=True`` when the chat
    template already opened the block in the prompt.
    """

    def __init__(self, *, primed: bool = False) -> None:
        self._inside = primed
        self._buffer = ""
        self._reasoning: list[str] = []

    @property
    def reasoning(self) -> str:
        return "".join(self._reasoning).strip()

    def feed(self, delta: str) -> str:
        self._buffer += delta
        out: list[str] = []
        while self._buffer:
            tag = CLOSE if self._inside else OPEN
            index = self._buffer.find(tag)
            sink = self._reasoning if self._inside else out
            if index >= 0:
                sink.append(self._buffer[:index])
                self._buffer = self._buffer[index + len(tag) :]
                self._inside = not self._inside
                continue
            keep = _partial_suffix(self._buffer, tag)
            cut = len(self._buffer) - keep
            sink.append(self._buffer[:cut])
            self._buffer = self._buffer[cut:]
            break
        return "".join(out)

    def flush(self) -> str:
        """Release whatever was held back waiting for a tag to complete."""
        rest, self._buffer = self._buffer, ""
        if self._inside:
            self._reasoning.append(rest)
            return ""
        return rest


def _partial_suffix(text: str, tag: str) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of ``tag``."""
    for size in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:size]):
            return size
    return 0
