from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True)


@app.callback()
def _group() -> None:
    """Placeholder."""


adapter_app = typer.Typer(no_args_is_help=True)


@adapter_app.callback()
def _adapter_group() -> None:
    """Placeholder."""
