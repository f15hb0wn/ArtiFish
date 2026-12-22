"""Helpers shared by the command modules."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from artifish.config import Settings, load_settings

#: Results go to stdout so they can be piped; progress and notes go to stderr.
out = Console(soft_wrap=True)
err = Console(stderr=True, soft_wrap=True)


class SettingsLoader:
    """Defers reading settings until a command actually needs them."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._settings: Settings | None = None

    def get(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings(self._path)
        return self._settings


def settings_from(ctx: typer.Context) -> Settings:
    """Settings for a command, including when a sub-app is run on its own."""
    loader = ctx.find_object(SettingsLoader) or SettingsLoader()
    return loader.get()
