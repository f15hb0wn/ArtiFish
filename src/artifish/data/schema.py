"""The chat-format training example and its checks.

One example is ``{"messages": [...], "meta": {"family": ...}}``. Checking rows
here, before any GPU is involved, is far cheaper than finding out from a loss
curve that a tenth of the dataset had no answer to learn from.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from artifish.errors import DataError
from artifish.fsio import read_jsonl, utf8_required

Example = dict[str, Any]

ROLES = ("system", "user", "assistant", "tool")
CSV_COLUMNS = ("instruction", "input_text", "output_text")
UNKNOWN_FAMILY = "unknown"

#: Problems quoted in an error message before it is cut short.
_SHOWN = 5


def from_instruction(
    instruction: str, input_text: str, output_text: str, *, family: str
) -> Example:
    """A single-turn example: the instruction, a blank line, then the input."""
    parts = [part for part in (instruction.strip(), input_text.strip("\r\n")) if part.strip()]
    return {
        "messages": [
            {"role": "user", "content": "\n\n".join(parts)},
            {"role": "assistant", "content": output_text},
        ],
        "meta": {"family": family},
    }


def family_of(example: Example) -> str:
    """The group used for balancing and stratifying."""
    meta = example.get("meta")
    family = meta.get("family") if isinstance(meta, dict) else None
    return family if isinstance(family, str) and family else UNKNOWN_FAMILY


def validate_example(row: Any) -> list[str]:
    """Everything wrong with ``row``; an empty list means it is usable."""
    if not isinstance(row, dict):
        return ["the example is not an object"]
    problems = _check_meta(row.get("meta"))
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        return [*problems, "'messages' must be a non-empty list"]
    shape = [p for i, message in enumerate(messages) for p in _check_message(i, message)]
    if shape:
        return problems + shape  # the order checks below rely on well-formed turns
    # Half of a surrogate pair passes as text but cannot be written to a file.
    if not is_encodable(json.dumps(row, ensure_ascii=False, default=str)):
        problems.append("a value has an unpaired surrogate and is not valid Unicode")
    return problems + _check_tools(row.get("tools")) + _check_order(messages)


def _check_tools(tools: Any) -> list[str]:
    if tools is None or (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        return []
    return ["'tools' must be a list of tool definitions, each an object"]


def _check_meta(meta: Any) -> list[str]:
    if meta is None:
        return []
    if not isinstance(meta, dict):
        return ["'meta' must be an object"]
    family = meta.get("family")
    if family is not None and (not isinstance(family, str) or not family.strip()):
        return ["meta.family must be a non-empty string"]
    return []


def _check_message(index: int, message: Any) -> list[str]:
    where = f"messages[{index}]"
    if not isinstance(message, dict):
        return [f"{where} is not an object"]
    role = message.get("role")
    if role not in ROLES:
        return [f"{where}: unknown role {role!r} (use one of {', '.join(ROLES)})"]
    calls = message.get("tool_calls")
    problems = []
    if calls is not None:
        if role != "assistant":
            problems.append(f"{where}: only assistant turns can have tool_calls")
        elif not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
            problems.append(f"{where}: tool_calls must be a list of objects")
    content = message.get("content")
    if content is None and calls:
        return problems
    if not isinstance(content, str):
        problems.append(f"{where}: content must be a string")
    elif not content.strip() and not calls:
        problems.append(f"{where}: {role} content is empty")
    elif not is_encodable(content):
        problems.append(f"{where}: content has an unpaired surrogate and is not valid Unicode")
    return problems


def is_encodable(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _check_order(messages: list[dict[str, Any]]) -> list[str]:
    problems = []
    roles = [m["role"] for m in messages]
    if "user" not in roles:
        problems.append("there is no user turn")
    if roles[-1] != "assistant":
        problems.append(f"the last turn must be the assistant's, not the {roles[-1]}'s")
    previous: dict[str, Any] | None = None
    open_calls: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "system" and index > 0:
            problems.append(f"messages[{index}]: a system turn may only come first")
            continue
        if role != "system":
            problem = _bad_transition(previous, message, open_calls)
            if problem:
                problems.append(f"messages[{index}]: {problem}")
            previous = message
        if role == "assistant":
            open_calls = message.get("tool_calls") or []
    return problems


def _bad_transition(
    previous: dict[str, Any] | None, message: dict[str, Any], open_calls: list[dict[str, Any]]
) -> str | None:
    """Why ``message`` cannot follow ``previous`` (system turns are skipped)."""
    role = message["role"]
    before = previous["role"] if previous else None
    if role == "tool":
        if not open_calls:
            return "a tool turn must follow an assistant turn with tool_calls"
        known = {call["id"] for call in open_calls if "id" in call}
        call_id = message.get("tool_call_id")
        if call_id is not None and known and call_id not in known:
            return f"tool_call_id {call_id!r} does not match a preceding call"
        return None
    if before is None:
        return None if role == "user" else "the conversation must start with a user turn"
    if before == "assistant" and previous is not None and previous.get("tool_calls"):
        return "the tool calls before this turn have no result"
    allowed = {"user": ("assistant",), "assistant": ("user",), "tool": ("assistant",)}
    if role not in allowed[before]:
        return f"{role} turn directly after {before} turn"
    return None


def load_examples(path: Path | str) -> list[Example]:
    """Read and check a JSONL or instruction CSV dataset.

    Raises :class:`DataError` naming the first bad rows, so that a training run
    never starts on data that is partly unusable.
    """
    path = Path(path)
    rows = list(read_examples(path))
    if not rows:
        raise DataError(f"{path}: no examples")
    problems = [f"example {n}: {p}" for n, row in enumerate(rows, 1) for p in validate_example(row)]
    if problems:
        more = f" (and {len(problems) - _SHOWN} more)" if len(problems) > _SHOWN else ""
        raise DataError(f"{path}: " + "; ".join(problems[:_SHOWN]) + more)
    return rows


def read_examples(
    path: Path | str, *, family: str | None = None, backslash_escapes: bool = False
) -> Iterator[Example]:
    """Yield rows without checking them. The last two arguments apply to CSV only."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        yield from _read_csv(path, family=family, backslash_escapes=backslash_escapes)
    else:
        yield from read_jsonl(path)


def _read_csv(path: Path, *, family: str | None, backslash_escapes: bool) -> Iterator[Example]:
    for number, row in read_csv_rows(path, CSV_COLUMNS, backslash_escapes=backslash_escapes):
        instruction, input_text, output_text = (row[column] for column in CSV_COLUMNS)
        if not (instruction or input_text).strip() or not output_text.strip():
            raise DataError(f"{path}:{number}: the instruction or the output is empty")
        name = family or (row.get("family") or "").strip() or _slug(instruction)
        yield from_instruction(instruction, input_text, output_text, family=name)


def read_csv_rows(
    path: Path, required: tuple[str, ...], *, backslash_escapes: bool = False
) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield (line number, row), insisting on a consistent number of columns.

    ArtiFish 0.1 exported CSV without quotes and with backslash escapes. Such a
    file still parses as ordinary CSV, only into the wrong columns, so a row of
    the wrong width is an error here instead of silently dropped text.
    """
    if not path.is_file():
        raise DataError(f"{path}: file not found")
    # The legacy reading of quotes: a quote is an ordinary character.
    dialect: dict[str, Any] = (
        {"escapechar": "\\", "quoting": csv.QUOTE_NONE} if backslash_escapes else {"strict": True}
    )
    with utf8_required(path), path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, **dialect)
        try:
            missing = [c for c in required if c not in (reader.fieldnames or [])]
            if missing:
                raise DataError(f"{path}: missing CSV column(s): {', '.join(missing)}")
            for row in reader:
                if None in row or None in row.values():
                    raise DataError(
                        f"{path}:{reader.line_num}: wrong number of columns. If ArtiFish 0.1 "
                        "exported this file, run 'artifish data convert --backslash-escapes'"
                    )
                yield reader.line_num, row
        except csv.Error as exc:
            raise DataError(f"{path}:{reader.line_num}: invalid CSV ({exc})") from None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48].strip("_") or UNKNOWN_FAMILY
