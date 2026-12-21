"""``artifish chat``: the same conversation in a browser or a terminal."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Annotated

import typer

from artifish.chat.backends import ChatBackend, EndpointBackend, LocalBackend
from artifish.cliutil import settings_from
from artifish.config import Settings, is_loopback
from artifish.deps import require
from artifish.errors import ConfigError

app = typer.Typer(no_args_is_help=True)

Local = Annotated[
    bool, typer.Option("--local", help="Load the model in this process instead of using a server.")
]
Adapter = Annotated[
    Path | None, typer.Option(help="LoRA adapter or training run directory. Needs --local.")
]
Model = Annotated[
    str | None,
    typer.Option(help="Served model name, or with --local a Hugging Face id or directory."),
]


@app.command()
def web(
    ctx: typer.Context, local: Local = False, adapter: Adapter = None, model: Model = None
) -> None:
    """Chat in the browser."""
    from artifish.chat.app import launch
    from artifish.chat.security import check_exposure
    from artifish.chat.session import Grounding

    settings = settings_from(ctx)
    # Both before spending minutes on loading a model.
    check_exposure(settings.chat)
    require("gradio", extra="chat")
    with (
        contextlib.closing(open_backend(settings, local, adapter, model)) as backend,
        contextlib.closing(Grounding(settings)) as grounding,
    ):
        page = launch(settings, backend, grounding)
        host = settings.chat.host
        address = f"[{host}]" if ":" in host else host
        typer.echo(
            f"Chat with {backend.name} at http://{address}:{settings.chat.port} (Ctrl+C stops)",
            err=True,
        )
        if not is_loopback(host):
            typer.echo(
                "warning: this page is served without encryption, login included; "
                "put a TLS reverse proxy in front of it",
                err=True,
            )
        page.block_thread()


@app.command()
def terminal(
    ctx: typer.Context, local: Local = False, adapter: Adapter = None, model: Model = None
) -> None:
    """Chat in the terminal. /docs and /web switch grounding on; /help lists commands."""
    from artifish.chat.session import ChatSession, Grounding
    from artifish.chat.terminal import repl

    settings = settings_from(ctx)
    with (
        contextlib.closing(open_backend(settings, local, adapter, model)) as backend,
        contextlib.closing(Grounding(settings)) as grounding,
    ):
        typer.echo(f"Chatting with {backend.name}. /help lists commands.", err=True)
        repl(ChatSession(backend, settings, grounding), interactive=sys.stdin.isatty())


def open_backend(
    settings: Settings, local: bool, adapter: Path | None, model: str | None
) -> ChatBackend:
    """Apply the command-line choices to a copy of the settings and open the backend."""
    settings = settings.model_copy(deep=True)
    if not local:
        if adapter is not None:
            raise ConfigError(
                "--adapter needs --local; for a served adapter use --model with its name"
            )
        settings.endpoint.model = model or settings.endpoint.model
        return EndpointBackend(settings)
    if model is not None:
        settings.model.id, settings.model.path = model, None
    typer.echo(f"Loading {settings.model.path or settings.model.id} ...", err=True)
    return LocalBackend.load(settings, adapter=adapter)
