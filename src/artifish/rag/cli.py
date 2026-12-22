"""``artifish rag``: index documents, search them and measure the search."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from artifish.cliutil import settings_from
from artifish.errors import DataError
from artifish.rag import web as web_search
from artifish.rag.evaluate import evaluate, load_questions
from artifish.rag.ingest import MANIFEST_NAME, Manifest, Report, run_ingest
from artifish.rag.retrieve import Passage, open_retriever
from artifish.rag.store import open_store

app = typer.Typer(no_args_is_help=True)

_PREVIEW_CHARS = 300

Json = Annotated[bool, typer.Option("--json", help="Print JSON.")]
TopK = Annotated[int | None, typer.Option("--top-k", "-k", min=1, help="Default: rag.top_k.")]


def _note(text: str) -> None:
    typer.echo(_printable(text), err=True)


def _printable(text: str) -> str:
    """Documents and file names may carry terminal control sequences."""
    return "".join(c if c.isprintable() or c in "\n\t" else "\ufffd" for c in text)


def _dump(value: object) -> None:
    typer.echo(json.dumps(value, indent=2, ensure_ascii=False))


@app.command()
def ingest(
    ctx: typer.Context,
    data_dir: Annotated[
        Path | None, typer.Option(help="Documents to index. Default: rag.data_dir.")
    ] = None,
    *,
    prune: Annotated[
        bool, typer.Option(help="Remove documents that no longer exist from the index.")
    ] = True,
    allow_empty: Annotated[
        bool, typer.Option("--allow-empty", help="Allow removing every indexed document.")
    ] = False,
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="Drop the collection first, for a new embedding model."),
    ] = False,
    as_json: Json = False,
) -> None:
    """Index new and changed documents; exits with 3 if any could not be read."""
    report = run_ingest(
        settings_from(ctx),
        data_dir=data_dir,
        prune=prune,
        allow_empty=allow_empty,
        rebuild=rebuild,
        progress=lambda n, total, path, outcome: (
            None if outcome == "unchanged" else _note(f"[{n}/{total}] {path}: {outcome}")
        ),
    )
    if as_json:
        _dump(asdict(report))
    else:
        _summarise(report)
    if report.failed:
        raise typer.Exit(DataError.exit_code)


def _summarise(report: Report) -> None:
    for path, advice in report.unsupported.items():
        _note(f"unsupported: {path}: {advice}")
    for path in report.skipped_links:
        _note(f"skipped: {path}: links are followed only to files inside the data directory")
    for path in report.empty:
        _note(f"empty: {path}: contains no text")
    for path in report.missing:
        _note(f"missing: {path}: still indexed; run with --prune to remove it")
    for path, error in report.failed.items():
        _note(f"failed: {path}: {error}")
    typer.echo(
        f"{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged, {len(report.removed)} removed, "
        f"{len(report.failed)} failed; {report.chunks_written} chunks written"
    )


@app.command()
def query(
    ctx: typer.Context,
    text: Annotated[str, typer.Argument(help="What to search for.")],
    top_k: TopK = None,
    as_json: Json = False,
) -> None:
    """Show the passages that a question would retrieve."""
    with open_retriever(settings_from(ctx)) as retriever:
        _show(retriever.retrieve(text, top_k), as_json=as_json)


def _show(passages: list[Passage], *, as_json: bool) -> None:
    if as_json:
        _dump([asdict(passage) for passage in passages])
        return
    if not passages:
        _note("nothing found")
    for number, passage in enumerate(passages, start=1):
        preview = " ".join(passage.text.split())
        if len(preview) > _PREVIEW_CHARS:
            preview = preview[:_PREVIEW_CHARS] + "..."
        typer.echo(_printable(f"[{number}] {passage.score:.3f} {passage.source}\n    {preview}"))


@app.command()
def status(ctx: typer.Context, as_json: Json = False) -> None:
    """Show what is indexed and which files failed."""
    settings = settings_from(ctx)
    with closing(open_store(settings)) as store:
        info, chunks = store.info(), store.count()
    # Without a manifest the index was filled from another machine.
    path = settings.rag.state_dir / MANIFEST_NAME
    records = {}
    if path.is_file():
        with closing(Manifest(path, info.index_id)) as manifest:
            records = manifest.records()
    files = Counter(record.status for record in records.values())
    failed = {name: record.error for name, record in records.items() if record.status == "failed"}
    if as_json:
        _dump({**asdict(info), "chunks": chunks, "files": dict(files), "failed": failed})
        return
    typer.echo(f"store:      {info.backend} {info.location}")
    typer.echo(f"collection: {info.collection}")
    typer.echo(f"embeddings: {info.embedding_model} ({info.dimension} dimensions)")
    typer.echo(f"chunks:     {chunks}")
    typer.echo(
        f"files:      {files['indexed']} indexed, {files['failed']} failed, "
        f"{files['pending']} interrupted"
    )
    for name, error in failed.items():
        _note(f"failed: {name}: {error}")


@app.command("eval")
def evaluate_command(
    ctx: typer.Context,
    questions: Annotated[
        Path, typer.Argument(help='JSONL of {"query": text, "sources": \\[relative paths]}.')
    ],
    top_k: TopK = None,
    as_json: Json = False,
) -> None:
    """Measure recall@k and MRR, to tune retrieval before retraining anything."""
    rows = load_questions(questions)
    settings = settings_from(ctx)
    with open_retriever(settings) as retriever:
        scores = evaluate(retriever, rows, settings.rag.top_k if top_k is None else top_k)
    if as_json:
        _dump(asdict(scores))
        return
    for text in scores.missed:
        _note(f"missed: {text}")
    typer.echo(
        f"recall@{scores.k} {scores.recall:.3f}, MRR {scores.mrr:.3f} "
        f"over {scores.queries} questions"
    )


@app.command()
def web(
    ctx: typer.Context,
    text: Annotated[str, typer.Argument(help="What to search for.")],
    as_json: Json = False,
) -> None:
    """Try the configured web search provider."""
    _show(web_search.search(settings_from(ctx).web, text), as_json=as_json)
