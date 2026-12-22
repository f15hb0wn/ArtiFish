"""``artifish train``: check, run, merge and download."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer

from artifish.cliutil import err, settings_from
from artifish.errors import ConfigError
from artifish.redact import redact, redact_mapping
from artifish.train.preflight import Report, inspect_recipe
from artifish.train.recipe import load_recipe

app = typer.Typer(no_args_is_help=True)

RecipeArg = Annotated[Path, typer.Argument(help="Recipe YAML file.")]
SetOption = Annotated[
    list[str] | None,
    typer.Option("--set", help="Override a recipe key, e.g. --set training.epochs=1. Repeatable."),
]
JsonOption = Annotated[bool, typer.Option("--json", help="Print the result as JSON.")]


@app.command()
def check(
    ctx: typer.Context, recipe: RecipeArg, set_: SetOption = None, as_json: JsonOption = False
) -> None:
    """Look for problems in a recipe and its data without training."""
    report = inspect_recipe(load_recipe(recipe, set_ or ()), token=_token(ctx))
    if as_json:
        typer.echo(json.dumps(redact_mapping(report.as_dict()), indent=2))
    else:
        _print_report(report, to_stderr=False)
    if report.errors:
        raise typer.Exit(ConfigError.exit_code)


@app.command()
def run(
    ctx: typer.Context,
    recipe: RecipeArg,
    set_: SetOption = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue from the last checkpoint in output_dir.")
    ] = False,
    as_json: JsonOption = False,
) -> None:
    """Check the recipe, then train a LoRA adapter."""
    from artifish.train import trainer

    loaded = load_recipe(recipe, set_ or ())
    token = _token(ctx)
    trainer.import_backend(loaded)
    report = inspect_recipe(loaded, token=token, resume=resume)
    _print_report(report, to_stderr=True)
    if report.errors:
        raise ConfigError("the recipe did not pass its checks; nothing was trained")
    manifest = trainer.run(loaded, token=token, resume=resume)
    if as_json:
        typer.echo(json.dumps(manifest, indent=2))
        return
    typer.echo(f"adapter: {loaded.adapter_dir}")
    typer.echo(f"manifest: {loaded.manifest_path}")
    for name, value in manifest["metrics"].items():
        typer.echo(f"{name}: {_short(value)}")
    err.print(
        "A low loss is weak evidence of quality. Compare the adapter with the base model on "
        "held-out prompts ('artifish eval') before serving it."
    )


@app.command()
def merge(
    ctx: typer.Context,
    source: Annotated[Path, typer.Argument(help="Run directory or adapter directory.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="New directory to write.")],
    base: Annotated[
        str | None, typer.Option("--base", help="Base model, if not the one recorded.")
    ] = None,
) -> None:
    """Write a standalone model with the adapter baked in, for offline use.

    Prefer serving the adapter next to its base model: it can be removed again
    at any time, which makes a rollback instant.
    """
    from artifish.train.merge import merge_adapter

    err.print(
        "Merging is for places that cannot load adapters. Serving the adapter separately keeps "
        "rollback instant."
    )
    typer.echo(str(merge_adapter(source, output, base=base, token=_token(ctx))))


@app.command()
def download(
    ctx: typer.Context,
    *,
    model: Annotated[
        str | None, typer.Argument(help="Model id (default: model.id in the settings).")
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Directory (default: the Hugging Face cache)."),
    ] = None,
    revision: Annotated[
        str | None, typer.Option("--revision", help="Branch, tag or commit to pin.")
    ] = None,
    max_workers: Annotated[
        int,
        typer.Option(
            min=1, max=32, help="Parallel downloads. Many can exhaust unified-memory machines."
        ),
    ] = 4,
    as_json: JsonOption = False,
) -> None:
    """Download a model snapshot and print where it is and its commit."""
    from artifish.train.download import download_model

    settings = settings_from(ctx)
    snapshot = download_model(
        model or settings.model.id,
        # model.path describes where the *configured* model lives, not any other.
        output=output or (settings.model.path if model is None else None),
        revision=revision,
        token=_token(ctx),
        max_workers=max_workers,
    )
    if as_json:
        typer.echo(json.dumps(asdict(snapshot), indent=2))
    else:
        typer.echo(f"path: {snapshot.path}\nrevision: {snapshot.revision}")


def _token(ctx: typer.Context) -> str | None:
    token = settings_from(ctx).hub.token
    return token.get_secret_value() if token else None


def _print_report(report: Report, *, to_stderr: bool) -> None:
    for name, value in report.stats.items():
        typer.echo(f"{name}: {_short(value)}", err=to_stderr)
    for label, colour, lines in (
        ("note", None, report.notes),
        ("warning", typer.colors.YELLOW, report.warnings),
        ("error", typer.colors.RED, report.errors),
    ):
        for line in lines:
            typer.secho(f"{label}: {redact(line)}", fg=colour, err=to_stderr)
    if not report.errors and not report.warnings:
        typer.echo("no problems found", err=to_stderr)


def _short(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)
