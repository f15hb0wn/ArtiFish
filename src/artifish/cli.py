"""The ``artifish`` command.

Each area owns a ``cli.py`` exposing a Typer ``app``; this module mounts them
and turns :class:`ArtifishError` into a one-line message and an exit code.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

from artifish import __version__
from artifish.chat.cli import app as chat_app
from artifish.cliutil import SettingsLoader
from artifish.data.cli import app as data_app
from artifish.doctor import app as doctor_app
from artifish.errors import ArtifishError
from artifish.eval.cli import app as eval_app
from artifish.rag.cli import app as rag_app
from artifish.redact import configure_logging, redact
from artifish.serve.cli import adapter_app
from artifish.serve.cli import app as serve_app
from artifish.train.cli import app as train_app

app = typer.Typer(
    name="artifish",
    help="Tune, evaluate, ground and deploy open-weight LLMs.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # locals can hold credentials
)
app.add_typer(data_app, name="data", help="Build, clean and check training datasets.")
app.add_typer(train_app, name="train", help="Fine-tune LoRA adapters from a recipe.")
app.add_typer(eval_app, name="eval", help="Score models and gate promotions.")
app.add_typer(rag_app, name="rag", help="Index documents and retrieve context.")
app.add_typer(serve_app, name="serve", help="Launch, check and benchmark a model server.")
app.add_typer(adapter_app, name="adapter", help="Promote and roll back LoRA adapters.")
app.add_typer(chat_app, name="chat", help="Chat with a model in the browser or terminal.")
app.add_typer(doctor_app, name="doctor", help="Check this machine and your settings.")


def _version(show: bool) -> None:
    if show:
        typer.echo(f"artifish {__version__}")
        raise typer.Exit


@app.callback()
def root(
    ctx: typer.Context,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Settings file (default settings.yaml).")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
    _show: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    configure_logging(logging.DEBUG if verbose else logging.INFO)
    # Loaded on first use so that --help never depends on a valid config.
    ctx.obj = SettingsLoader(config)


def main() -> None:
    try:
        app()
    except ArtifishError as exc:
        typer.secho(f"error: {redact(str(exc))}", err=True, fg=typer.colors.RED)
        sys.exit(exc.exit_code)
