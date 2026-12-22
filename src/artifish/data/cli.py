"""``artifish data``: build, clean and check training datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from artifish.cliutil import err, out, settings_from
from artifish.data.balance import DEFAULT_CAP
from artifish.data.balance import balance as balance_examples
from artifish.data.dedup import DEFAULT_THRESHOLD
from artifish.data.dedup import dedup as dedup_examples
from artifish.data.precinct import fetch_records
from artifish.data.sanitize import Leak, Sanitizer
from artifish.data.schema import Example, load_examples, read_examples, validate_example
from artifish.data.split import DEFAULT_EVAL_FRACTION
from artifish.data.split import split as split_examples
from artifish.data.stats import compute_stats, render_stats
from artifish.data.syslog import (
    DEFAULT_PER_STREAM,
    BuildResult,
    build_parser_examples,
    build_syslog_examples,
    load_parser_rows,
    load_products,
    load_records,
    select_records,
)
from artifish.errors import ConfigError, DataError
from artifish.fsio import write_jsonl

app = typer.Typer(no_args_is_help=True)

_SHOWN = 10

Input = Annotated[Path, typer.Argument(help="Dataset to read (.jsonl, or .csv).")]
Output = Annotated[Path, typer.Option("--output", "-o", help="JSONL file to write.")]
Force = Annotated[bool, typer.Option("--force", help="Replace an existing output file.")]
Json = Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")]
Seed = Annotated[int, typer.Option(help="Same seed, same result.")]
Threshold = Annotated[
    float, typer.Option(help="Word-shingle similarity (Jaccard) that counts as a duplicate.")
]
Products = Annotated[
    Path | None, typer.Option(help="Directory of product JSON files naming each stream's product.")
]
PerStream = Annotated[int, typer.Option(min=1, help="Most records to use per log source.")]
Limit = Annotated[int | None, typer.Option(min=1, help="Most records to use in total.")]
Domains = Annotated[
    list[str] | None,
    typer.Option("--internal-domain", help="Replace hosts under this domain. Repeatable."),
]
Protect = Annotated[
    Path | None,
    typer.Option(
        help="YAML file with lists of internal_domains, usernames and organisations to replace."
    ),
]
SaltFile = Annotated[
    Path | None,
    typer.Option(help="File with a secret key, for the same stand-ins in several runs."),
]


@app.command()
def convert(
    source: Input,
    *,
    output: Output,
    family: Annotated[
        str | None,
        typer.Option(help="Family for all rows (default: a 'family' column or the instruction)."),
    ] = None,
    backslash_escapes: Annotated[
        bool, typer.Option(help="Read the unquoted, backslash-escaped CSV of ArtiFish 0.1.")
    ] = False,
    force: Force = False,
) -> None:
    """Convert an instruction,input_text,output_text CSV to chat JSONL."""
    _check_output(output, [source], force)
    if source.suffix.lower() != ".csv":
        raise ConfigError(f"{source}: expected a .csv file")
    rows = list(read_examples(source, family=family, backslash_escapes=backslash_escapes))
    if not rows:
        raise DataError(f"{source}: no rows")
    _write(output, rows)


@app.command()
def validate(source: Input, as_json: Json = False) -> None:
    """Check every example; exits with status 3 if any is unusable."""
    total = 0
    problems = []
    for total, row in enumerate(read_examples(source), start=1):
        problems += [{"example": total, "problem": problem} for problem in validate_example(row)]
    bad = len({p["example"] for p in problems})
    if as_json:
        _print_json({"examples": total, "invalid": bad, "problems": problems})
    else:
        for problem in problems[:_SHOWN]:
            typer.echo(f"example {problem['example']}: {problem['problem']}")
        if len(problems) > _SHOWN:
            typer.echo(f"... and {len(problems) - _SHOWN} more problems")
    if total == 0:
        raise DataError(f"{source}: no examples")
    if bad:
        raise DataError(f"{source}: {bad} of {total} examples are unusable")
    if not as_json:
        typer.echo(f"{total} examples, all valid")


@app.command()
def sanitize(
    source: Input,
    *,
    output: Output,
    internal_domain: Domains = None,
    protect: Protect = None,
    salt_file: SaltFile = None,
    force: Force = False,
    as_json: Json = False,
) -> None:
    """Replace addresses, names and credentials with consistent stand-ins.

    Nothing is written if a protected value would still be in the output.
    """
    _check_output(output, [source], force)
    sanitizer = _sanitizer(internal_domain, protect, salt_file)
    result = sanitizer.sanitize(load_examples(source))
    _report_leaks(result.leaks)
    _report_kept(sanitizer, result.rows)
    count = write_jsonl(output, result.rows)
    if as_json:
        _print_json(
            {
                "examples": count,
                "replaced": result.replaced,
                "inside_longer_words": len(result.leaks),
            }
        )
        return
    shown = ", ".join(f"{kind} {n}" for kind, n in result.replaced.items()) or "nothing"
    out.print(f"{count} examples written to {output}", markup=False, highlight=False)
    out.print(f"replaced: {shown}", markup=False, highlight=False)


@app.command()
def dedup(
    source: Input,
    *,
    output: Output,
    threshold: Threshold = DEFAULT_THRESHOLD,
    force: Force = False,
) -> None:
    """Drop exact and near-duplicate examples, keeping the first of each."""
    _check_output(output, [source], force)
    result = dedup_examples(load_examples(source), threshold=threshold)
    _write(output, result.kept, f"dropped {result.exact} exact and {result.near} near duplicates")


@app.command()
def balance(
    source: Input,
    *,
    output: Output,
    cap: Annotated[
        float, typer.Option(help="Largest share of the result one family may have.")
    ] = DEFAULT_CAP,
    seed: Seed = 0,
    force: Force = False,
) -> None:
    """Cap every family at a share of the final dataset."""
    _check_output(output, [source], force)
    result = balance_examples(load_examples(source), cap=cap, seed=seed)
    cut = [f"{f} {n} -> {result.after[f]}" for f, n in result.before.items() if result.after[f] < n]
    _write(output, result.kept, f"reduced: {', '.join(cut)}" if cut else "nothing to reduce")


@app.command()
def split(
    source: Input,
    *,
    train: Annotated[Path, typer.Option(help="JSONL file for the training part.")],
    evaluation: Annotated[Path, typer.Option("--eval", help="JSONL file for the evaluation part.")],
    eval_fraction: Annotated[
        float, typer.Option(help="Share of each family to set aside.")
    ] = DEFAULT_EVAL_FRACTION,
    threshold: Threshold = DEFAULT_THRESHOLD,
    seed: Seed = 0,
    force: Force = False,
) -> None:
    """Split into train and eval parts that share no near-identical prompts."""
    _check_output(train, [source], force)
    _check_output(evaluation, [source, train], force)
    result = split_examples(
        load_examples(source), eval_fraction=eval_fraction, threshold=threshold, seed=seed
    )
    if result.not_evaluated:
        _note(f"too few unrelated rows to evaluate: {', '.join(result.not_evaluated)}")
    _write(train, result.train)
    _write(evaluation, result.evaluation)


@app.command()
def stats(source: Input, threshold: Threshold = DEFAULT_THRESHOLD, as_json: Json = False) -> None:
    """Show families, roles, lengths and duplicates."""
    result = compute_stats(load_examples(source), threshold=threshold)
    if as_json:
        _print_json(result)
    else:
        typer.echo(render_stats(result))


@app.command()
def syslog(
    source: Annotated[Path, typer.Argument(help="Exported log records (.jsonl or .csv).")],
    *,
    output: Output,
    products: Products = None,
    internal_domain: Domains = None,
    protect: Protect = None,
    salt_file: SaltFile = None,
    per_stream: PerStream = DEFAULT_PER_STREAM,
    limit: Limit = None,
    force: Force = False,
) -> None:
    """Build sanitised examples from an offline export of parsed log records."""
    _check_output(output, [source], force)
    records = select_records(load_records(source), per_stream=per_stream, limit=limit)
    sanitizer = _sanitizer(internal_domain, protect, salt_file)
    catalogue = load_products(products) if products else {}
    result = build_syslog_examples(records, products=catalogue, sanitizer=sanitizer)
    _write_built(output, result, sanitizer, str(source))


@app.command()
def parsers(
    source: Annotated[Path, typer.Argument(help="CSV with Product, Message, Code, Test columns.")],
    *,
    output: Output,
    internal_domain: Domains = None,
    protect: Protect = None,
    salt_file: SaltFile = None,
    force: Force = False,
) -> None:
    """Build sanitised examples from log messages paired with parser code."""
    _check_output(output, [source], force)
    sanitizer = _sanitizer(internal_domain, protect, salt_file)
    result = build_parser_examples(load_parser_rows(source), sanitizer=sanitizer)
    _write_built(output, result, sanitizer, str(source))


@app.command()
def precinct(
    ctx: typer.Context,
    *,
    output: Output,
    products: Products = None,
    internal_domain: Domains = None,
    protect: Protect = None,
    salt_file: SaltFile = None,
    per_stream: PerStream = DEFAULT_PER_STREAM,
    limit: Limit = None,
    insecure_tls: Annotated[
        bool,
        typer.Option("--insecure-tls", help="Do not verify the server certificate. Unsafe."),
    ] = False,
    force: Force = False,
) -> None:
    """Build sanitised examples from a WitFoo Precinct Cassandra cluster.

    Hosts, login and certificate authority come from the cassandra settings.
    """
    _check_output(output, [], force)
    sanitizer = _sanitizer(internal_domain, protect, salt_file)
    catalogue = load_products(products) if products else {}
    if insecure_tls:
        _note("the server certificate is not verified; the login can be intercepted")
    rows = fetch_records(settings_from(ctx).cassandra, insecure_tls=insecure_tls)
    records = select_records(rows, per_stream=per_stream, limit=limit)
    result = build_syslog_examples(records, products=catalogue, sanitizer=sanitizer)
    _write_built(output, result, sanitizer, "the cluster")


# --- shared steps -----------------------------------------------------------------


def _check_output(output: Path, inputs: list[Path], force: bool) -> None:
    """Refuse before any work is done, rather than after an hour of it."""
    for path in inputs:
        same = output.resolve() == path.resolve()
        if same or (output.exists() and path.exists() and output.samefile(path)):
            raise ConfigError(f"{output}: the output must be a different file from {path}")
    if output.is_dir():
        raise ConfigError(f"{output}: is a directory")
    if output.exists() and not force:
        raise ConfigError(f"{output} already exists; use --force to replace it")


def _sanitizer(domains: list[str] | None, protect: Path | None, salt: Path | None) -> Sanitizer:
    lists: dict[str, list[str]] = _read_protect(protect) if protect else {}
    try:
        key = salt.read_bytes().strip() if salt else None
    except OSError as exc:
        raise ConfigError(f"{salt}: cannot read the salt ({exc.strerror})") from None
    return Sanitizer(
        internal_domains=[*lists.get("internal_domains", []), *(domains or [])],
        usernames=lists.get("usernames", []),
        organisations=lists.get("organisations", []),
        salt=key,
    )


def _read_protect(path: Path) -> dict[str, list[str]]:
    allowed = ("internal_domains", "usernames", "organisations")
    try:
        lists = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read it ({exc.strerror})") from None
    except (yaml.YAMLError, UnicodeDecodeError):
        raise ConfigError(f"{path}: not valid YAML") from None
    if not isinstance(lists, dict) or not set(lists) <= set(allowed):
        raise ConfigError(f"{path}: expected only these lists: {', '.join(allowed)}")
    for name, values in lists.items():
        # Unquoted, a user called "no" or "1234" is read as something else than text.
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ConfigError(f"{path}: '{name}' must be a list of text; quote numbers and yes/no")
    return lists


def _report_leaks(leaks: list[Leak]) -> None:
    """Stop on certain leaks; mention names that are only part of a longer word."""
    exact = [leak for leak in leaks if leak.exact]
    for leak in leaks[:_SHOWN]:
        _note(str(leak))
    if len(leaks) > _SHOWN:
        _note(f"... and {len(leaks) - _SHOWN} more")
    if exact:
        raise DataError(f"{len(exact)} protected value(s) would remain; nothing was written")
    if leaks:
        _note("add these longer words to --protect if they also identify someone")


def _report_kept(sanitizer: Sanitizer, rows: list[Any]) -> None:
    """Name what was left in place on purpose, so that the reader can disagree."""
    if domains := sanitizer.kept_domains(rows):
        _note(
            f"host names under {_some(domains)} were kept; "
            "if they are yours, add --internal-domain for each"
        )
    if labels := sanitizer.kept_labels(rows):
        _note(
            f"{_some(labels)}: kept as an ordinary word, although a machine has this name; "
            "add it to --protect if it identifies someone"
        )
    if names := sorted(sanitizer.kept_names):
        _note(
            f"{_some(names)}: kept, because a product or vendor has the same name; "
            "add it to --protect if it identifies someone"
        )


def _some(values: list[str]) -> str:
    more = f" and {len(values) - _SHOWN} more" if len(values) > _SHOWN else ""
    return ", ".join(values[:_SHOWN]) + more


def _write_built(output: Path, result: BuildResult, sanitizer: Sanitizer, source: str) -> None:
    if not result.examples:
        raise DataError(
            f"{source}: no usable records; each needs a message and a stream or product"
        )
    _report_leaks(sanitizer.find_leaks(result.sources))
    _report_kept(sanitizer, result.sources)
    _write(output, result.examples, f"built from {result.records} records")


def _write(output: Path, rows: list[Example], remark: str = "") -> None:
    count = write_jsonl(output, rows)
    tail = f" ({remark})" if remark else ""
    out.print(f"{count} examples written to {output}{tail}", markup=False, highlight=False)


def _note(text: str) -> None:
    err.print(f"note: {text}", markup=False, highlight=False)


def _print_json(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=False))
