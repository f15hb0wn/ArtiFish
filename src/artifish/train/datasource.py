"""Load training examples from a local file or a Hugging Face dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from artifish.data.schema import Example, from_instruction, load_examples, validate_example
from artifish.deps import require
from artifish.errors import DataError
from artifish.fsio import sha256_file, sha256_text
from artifish.train.loading import hub_errors
from artifish.train.recipe import HUB_PREFIX

_COLUMNS = ("instruction", "input_text", "output_text")


@dataclass(frozen=True)
class LoadedDataset:
    path: str
    sha256: str
    examples: list[Example]

    def manifest(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "examples": len(self.examples)}


def load_dataset(spec: str, *, token: str | None = None) -> LoadedDataset:
    """Load ``spec``: a .jsonl or .csv file, or ``hub:org/name[@revision]``."""
    if spec.startswith(HUB_PREFIX):
        examples = _from_hub(spec, token)
        # There is no single file to hash, so hash what will be trained on.
        digest = sha256_text("\n".join(json.dumps(e, sort_keys=True) for e in examples))
    else:
        examples = load_examples(spec)
        digest = sha256_file(spec)
    if not examples:
        raise DataError(f"{spec}: the dataset has no examples")
    return LoadedDataset(spec, digest, examples)


def _from_hub(spec: str, token: str | None) -> list[Example]:
    name, _, revision = spec.removeprefix(HUB_PREFIX).partition("@")
    if not name:
        raise DataError(f"{spec}: expected hub:org/name or hub:org/name@revision")
    datasets = require("datasets", extra="train")
    try:
        table = datasets.load_dataset(name, split="train", revision=revision or None, token=token)
    # Covers a missing repository, no 'train' split, and network failures.
    except hub_errors(ValueError, datasets.exceptions.DatasetsError) as exc:
        raise DataError(f"{spec}: cannot load the 'train' split: {exc}") from exc
    columns = set(table.column_names)
    if "messages" not in columns and not columns.issuperset(_COLUMNS):
        raise DataError(
            f"{spec}: needs a 'messages' column, or {', '.join(_COLUMNS)}; "
            f"found {', '.join(sorted(columns))}"
        )
    examples = [_convert(row, name) for row in table]
    problems = [
        f"row {number}: {problem}"
        for number, example in enumerate(examples, start=1)
        for problem in validate_example(example)
    ]
    if problems:
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise DataError(f"{spec}: {'; '.join(problems[:5])}{more}")
    return examples


def _convert(row: dict[str, Any], family: str) -> Example:
    if row.get("messages") is not None:
        messages = [
            {k: _without_padding(v) for k, v in m.items() if v is not None or k == "content"}
            for m in row["messages"]
        ]
        example: Example = {"messages": messages, "meta": {"family": family}}
        if tools := _tools(row.get("tools")):
            example["tools"] = tools
        return example
    values = [row.get(column) or "" for column in _COLUMNS]
    return from_instruction(*(str(v) for v in values), family=family)


def _tools(value: Any) -> Any:
    """The tool definitions, which many datasets store as JSON text."""
    if not isinstance(value, str):
        return _without_padding(value)
    try:
        return json.loads(value) if value.strip() else None
    except ValueError:
        return value  # reported with its row number by the example check


def _without_padding(value: Any) -> Any:
    """Arrow gives every object in a column the union of all keys, padded with None."""
    if isinstance(value, dict):
        return {k: _without_padding(v) for k, v in value.items() if v is not None}
    return [_without_padding(v) for v in value] if isinstance(value, list) else value
