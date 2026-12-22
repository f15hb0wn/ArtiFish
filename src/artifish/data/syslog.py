"""Turn parsed log records and parser code into training examples.

A log record, called an artifact in WitFoo Precinct, is an object holding the
raw ``message``, the ``streamName`` of the source that sent it and the fields a
parser extracted. Each record becomes three tasks: extract the fields as JSON,
name the product, and explain the message.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from artifish.data.sanitize import Sanitizer
from artifish.data.schema import Example, from_instruction, read_csv_rows
from artifish.errors import DataError
from artifish.fsio import read_jsonl, sha256_text

Record = dict[str, Any]

_SURROGATE = re.compile("[\ud800-\udfff]")

DEFAULT_PER_STREAM = 1000
PARSER_COLUMNS = ("Product", "Message", "Code", "Test")

# Some exports lower-case their keys.
_CANONICAL_KEYS = {
    "streamname": "streamName",
    "clientip": "clientIP",
    "serverip": "serverIP",
    "username": "userName",
}
#: Bookkeeping of the exporting system. A model cannot read it off the message,
#: so asking for it would teach the model to invent values.
_INTERNAL_KEYS = frozenset(
    {
        "organization",
        "pipelineentrypoint",
        "pipelinename",
        "serversetids",
        "clientsetids",
        "filesetids",
        "usersetids",
        "matchedleadruleids",
        "foreignids",
        "id_raw",
        "partition",
        "fieldextractorname",
    }
)


@dataclass(frozen=True)
class Product:
    name: str
    #: Unknown for streams missing from the catalogue; then it is not taught.
    vendor: str | None


Products = dict[str, Product]


def load_products(directory: Path | str) -> Products:
    """Read a catalogue of ``{"name", "vendor_name", "streamNames": [...]}`` files."""
    directory = Path(directory)
    if not directory.is_dir():
        raise DataError(f"{directory}: product directory not found")
    products: Products = {}
    for file in sorted(directory.glob("*.json")):
        try:
            entry = json.loads(file.read_text(encoding="utf-8"))
            product = Product(entry["name"], entry["vendor_name"])
            streams = entry.get("streamNames") or []
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise DataError(f"{file}: not a product file ({exc!r})") from None
        products.update(dict.fromkeys(streams, product))
    return products


def load_records(path: Path | str) -> Iterator[Record]:
    """Read an offline export: a CSV with one column per field, or JSONL.

    A JSONL line is a record, or a row as the database stores it, where
    ``artifact_json`` or the incident in ``object`` is itself JSON text.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        for _, row in read_csv_rows(path, ("message",)):
            yield row
        return
    for row in read_jsonl(path):
        yield from unwrap(row)


def unwrap(row: Record) -> Iterator[Record]:
    """The records in a database row; unreadable parts are left out."""
    if isinstance(row.get("artifact_json"), str):
        record = _decode(row["artifact_json"])
        if record:
            yield record
    elif isinstance(row.get("object"), str):
        leads = _decode(row["object"]).get("leads")
        for lead in leads.values() if isinstance(leads, dict) else ():
            artifact = lead.get("artifact") if isinstance(lead, dict) else None
            if isinstance(artifact, dict):
                yield artifact
    else:
        yield row


def _decode(text: str) -> Record:
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def canonical_record(raw: Record) -> Record | None:
    """The record with canonical keys, or None when it cannot teach anything.

    Empty values and zeros are what the exporter writes for "not present".
    """
    record = {_CANONICAL_KEYS.get(key, key): value for key, value in raw.items() if value}
    message, stream = record.get("message"), record.get("streamName")
    if not isinstance(message, str) or not message.strip():
        return None
    if not isinstance(stream, str) or not stream.strip() or stream == "unknown":
        return None
    repaired: Record = _repair(record)
    return repaired


def _repair(value: Any) -> Any:
    """Replace halves of surrogate pairs, left where a log line was cut inside an emoji."""
    if isinstance(value, str):
        return _SURROGATE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {_repair(k): _repair(v) for k, v in value.items()}
    return [_repair(v) for v in value] if isinstance(value, list) else value


def select_records(
    raw: Iterable[Record], *, per_stream: int = DEFAULT_PER_STREAM, limit: int | None = None
) -> Iterator[Record]:
    """Usable records, at most ``per_stream`` of each log source."""
    taken: Counter[str] = Counter()
    for item in raw:
        if limit is not None and taken.total() >= limit:
            return
        record = canonical_record(item)
        if record is not None and taken[record["streamName"]] < per_stream:
            taken[record["streamName"]] += 1
            yield record


@dataclass(frozen=True)
class BuildResult:
    examples: list[Example]
    records: int
    #: Per example the cleaned values it was made of, to search for leaks. The
    #: fixed text around them ("Identify this syslog message") would be mistaken
    #: for a leak if an account were called "syslog".
    sources: list[Any]


def build_syslog_examples(
    records: Iterable[Record], *, products: Products, sanitizer: Sanitizer
) -> BuildResult:
    """Sanitised examples for selected records.

    The records are cleaned before the examples are built, so all tasks made
    from one record agree on its stand-ins. The sanitiser sees the internal
    fields too: the organisation is dropped below, but its name is what has to
    be found in the messages.
    """
    originals = list(records)
    # Only products that occur in the answers, to exempt as few names as possible.
    known = {s: products[s] for r in originals if (s := r["streamName"]) in products}
    for product in known.values():
        sanitizer.keep(name for name in (product.name, product.vendor) if name)
    for record in originals:
        sanitizer.learn(record)
    examples: list[Example] = []
    sources: list[Any] = []
    for record in originals:
        cleaned = sanitizer.clean({k: v for k, v in record.items() if not _is_internal(k)})
        listed = known.get(record["streamName"])
        product = (
            # The caller may have asked to protect the name of a vendor.
            Product(sanitizer.clean(listed.name), sanitizer.clean(listed.vendor))
            if listed
            else Product(cleaned["streamName"], None)
        )
        built = record_examples(cleaned, product)
        examples += built
        sources += [[cleaned, product.name, product.vendor]] * len(built)
    return BuildResult(examples, len(originals), sources)


def _is_internal(key: str) -> bool:
    return key.lower() in _INTERNAL_KEYS


def record_examples(record: Record, product: Product) -> list[Example]:
    """The three tasks for one record. The family is the log source."""
    message, stream = record["message"], record["streamName"]
    identity = f"Product: {product.name}"
    origin = f"a product called {product.name}"
    if product.vendor:
        identity += f"\nVendor: {product.vendor}"
        origin += f" by {product.vendor}"
    fields = "".join(f"\n{key}: {value}" for key, value in record.items() if key != "message")
    explanation = (
        f"This is a syslog message from {origin}. "
        f"The following fields were extracted from the message:{fields}"
    )
    tasks = {
        "artifact": (
            "Create a JSON artifact from the message",
            json.dumps(record, indent=4, ensure_ascii=False),
        ),
        "identify": ("Identify this syslog message", identity),
        "explain": ("Explain this syslog message", explanation),
    }
    return [
        _example(instruction, message, answer, family=stream, task=task, source=message)
        for task, (instruction, answer) in tasks.items()
    ]


def load_parser_rows(path: Path | str) -> Iterator[dict[str, str]]:
    """Read the CSV that pairs log messages with the parser code for them."""
    for _, row in read_csv_rows(Path(path), PARSER_COLUMNS):
        yield row


def build_parser_examples(rows: Iterable[dict[str, str]], *, sanitizer: Sanitizer) -> BuildResult:
    """Sanitised examples for rows of product, message, parser code and test."""
    originals = list(rows)
    for row in originals:
        sanitizer.learn(row)
    cleaned = [sanitizer.clean(row) for row in originals]
    pairs = [(example, row) for row in cleaned for example in parser_examples(row)]
    return BuildResult([e for e, _ in pairs], len(originals), [row for _, row in pairs])


def parser_examples(row: dict[str, str]) -> list[Example]:
    """Up to four tasks; those whose cells are empty are left out."""
    product, message, code, test = (row[column].strip() for column in PARSER_COLUMNS)
    if not product:
        return []
    tasks = [
        (
            "identify",
            "Identify this syslog message",
            message,
            message and f"This syslog message was probably generated by {product}.",
        ),
        (
            "write_parser",
            "Write a WitFoo Parser for this product, syslog message",
            message and f"{product}, {message}",
            code and f"Here is a WitFoo Parser for the syslog message: <code>{code}</code>",
        ),
        (
            "write_test",
            "Create a test for this WitFoo Parser",
            code,
            test and f"Here is a test for the WitFoo Parser: <code>{test}</code>",
        ),
        (
            "explain_code",
            "Explain this code",
            code,
            f"This code is a WitFoo Parser for the syslog messages created by {product}.",
        ),
    ]
    return [
        _example(instruction, asked, answer, family=product, task=task, source=code or message)
        for task, instruction, asked, answer in tasks
        if asked and answer
    ]


def _example(
    instruction: str, asked: str, answer: str, *, family: str, task: str, source: str
) -> Example:
    example = from_instruction(instruction, asked, answer, family=family)
    # The source keeps tasks made from one record on one side of a split: the
    # explanation of a message contains the answer to "identify this message".
    example["meta"] |= {"task": task, "source": sha256_text(source)[:16]}
    return example
