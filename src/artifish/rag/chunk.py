"""Split text into overlapping passages that fit an embedding model.

Breaks fall on headings, then paragraphs, lines, sentences and words, in that
order of preference. A passage that starts inside a section begins with the
section's heading path, because "restart the service" means nothing without
knowing which service the section was about.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from artifish.errors import ConfigError
from artifish.fsio import sha256_text

#: Bump when chunk boundaries change, so that existing files are re-indexed.
CHUNKER_VERSION = 1

_HEADING = re.compile(r"(#{1,6})\s+(\S.*)")
_FENCE = re.compile(r"\s*(```|~~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_HEADING_CHARS = 80


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    ordinal: int
    text: str


@dataclass(frozen=True)
class _Unit:
    """The smallest piece that is never split. ``glue`` joins it to its predecessor."""

    glue: str
    text: str
    path: str = ""  # headings above this unit
    heading: bool = False


def chunk_id(source: str, ordinal: int, text: str) -> str:
    """Identify a chunk by content, so re-indexing the same text is idempotent."""
    return sha256_text(f"{source}\0{ordinal}\0{text}")[:32]


def chunk_text(
    text: str, *, source: str, max_chars: int, overlap: int, headings: bool = False
) -> list[Chunk]:
    """Split ``text`` into chunks of at most ``max_chars`` characters."""
    if overlap > max_chars // 2:
        raise ConfigError(
            f"rag.chunk_overlap ({overlap}) must be at most half of rag.chunk_chars ({max_chars})"
        )
    units = _units(text, max_chars=max_chars, headings=headings)
    return [
        Chunk(chunk_id(source, number, body), source, number, body)
        for number, body in enumerate(_pack(units, max_chars, overlap))
    ]


# --- splitting --------------------------------------------------------------


def _units(text: str, *, max_chars: int, headings: bool) -> Iterator[_Unit]:
    path_limit = max_chars // 4
    limit = max_chars - path_limit - 2
    stack: list[tuple[int, str]] = []
    path, glue, fenced = "", "", False
    for line in text.split("\n"):
        if not line.strip():
            glue = "\n\n"
            continue
        fenced ^= bool(_FENCE.match(line))
        match = _HEADING.fullmatch(line.strip()) if headings and not fenced else None
        if match:
            level = len(match[1])
            stack = [entry for entry in stack if entry[0] < level]
            path = _heading_path(stack, path_limit)
            glue = "\n\n"
        for number, (joint, piece) in enumerate(_split_line(line.rstrip(), limit)):
            yield _Unit(glue if number == 0 else joint, piece, path, bool(match) and number == 0)
        if match:
            stack.append((level, match[2][:_HEADING_CHARS]))
            path = _heading_path(stack, path_limit)
        glue = "\n\n" if match else "\n"


def _heading_path(stack: list[tuple[int, str]], limit: int) -> str:
    # The nearest headings matter most, so shorten from the left.
    return " > ".join(name for _, name in stack)[-limit:]


def _split_line(line: str, limit: int) -> Iterator[tuple[str, str]]:
    """Yield ``(glue, piece)`` with sentences whole unless one exceeds ``limit``."""
    glue = ""
    for sentence in _SENTENCE_END.split(line):
        rest = sentence
        while len(rest) > limit:
            space = rest.rfind(" ", limit // 2, limit)
            cut = space if space > 0 else limit
            yield glue, rest[:cut]
            glue = " " if space > 0 else ""
            rest = rest[cut:].lstrip(" ")
        if rest:
            yield glue, rest
            glue = " "


# --- packing ----------------------------------------------------------------


def _pack(units: Iterator[_Unit], max_chars: int, overlap: int) -> Iterator[str]:
    buffer: list[_Unit] = []
    for unit in units:
        if unit.heading and _length(buffer) >= max_chars // 2:
            # A section boundary: overlap would only mix two topics.
            cut = _before_headings(buffer, len(buffer))
            yield _render(buffer[:cut])
            buffer = buffer[cut:]
        while buffer and _length([*buffer, unit]) > max_chars:
            cut = _cut(buffer, max_chars)
            yield _render(buffer[:cut])
            carried = _tail(buffer[:cut], overlap)
            while carried and _length([*carried, *buffer[cut:], unit]) > max_chars:
                carried = carried[1:]
            buffer = [*carried, *buffer[cut:]]
        buffer.append(unit)
    if buffer:
        yield _render(buffer)


def _length(buffer: list[_Unit]) -> int:
    if not buffer:
        return 0
    head = len(buffer[0].path) + 2 if buffer[0].path else 0
    return head + sum(len(u.glue) + len(u.text) for u in buffer) - len(buffer[0].glue)


def _render(buffer: list[_Unit]) -> str:
    head = f"{buffer[0].path}\n\n" if buffer[0].path else ""
    return head + buffer[0].text + "".join(u.glue + u.text for u in buffer[1:])


def _cut(buffer: list[_Unit], max_chars: int) -> int:
    """Where to end a full chunk: at a paragraph if one starts past the middle."""
    for index in range(len(buffer) - 1, 0, -1):
        if _length(buffer[:index]) < max_chars // 2:
            break
        if buffer[index].glue == "\n\n":
            return _before_headings(buffer, index)
    return _before_headings(buffer, len(buffer))


def _before_headings(buffer: list[_Unit], cut: int) -> int:
    """Move a cut back so that a heading stays with the text it introduces."""
    while cut > 1 and buffer[cut - 1].heading:
        cut -= 1
    return cut


def _tail(buffer: list[_Unit], overlap: int) -> list[_Unit]:
    start, size = len(buffer), 0
    while start > 0 and not buffer[start - 1].heading:
        size += len(buffer[start - 1].glue) + len(buffer[start - 1].text)
        if size > overlap:
            break
        start -= 1
    return buffer[start:]
