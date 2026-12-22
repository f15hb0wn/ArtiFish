"""``run.json``: what was trained, from what, with which versions, and how it ended."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from importlib import metadata
from typing import Any

from artifish import __version__
from artifish.errors import DataError
from artifish.fsio import write_json
from artifish.redact import redact
from artifish.train.datasource import LoadedDataset
from artifish.train.recipe import Recipe

_PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "unsloth", "datasets")


def read_manifest(recipe: Recipe) -> dict[str, Any]:
    """The manifest of an earlier run in this output directory, or an empty one."""
    path = recipe.manifest_path
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DataError(f"{path}: not valid JSON; move it away to start a new run") from exc
    if not isinstance(value, dict):
        raise DataError(f"{path}: expected an object")
    return value


class RunManifest:
    """Written at the start as failed, so a killed run never looks complete."""

    def __init__(
        self, recipe: Recipe, train: LoadedDataset, held_out: LoadedDataset | None
    ) -> None:
        self._path = recipe.manifest_path
        self.data: dict[str, Any] = {
            "base_model": recipe.base_model,
            "recipe": recipe.resolved(),
            "recipe_sha256": recipe.sha256(),
            "dataset": train.manifest(),
            "eval_dataset": held_out.manifest() if held_out else None,
            "versions": installed_versions(),
            "started_at": _now(),
            "finished_at": None,
            "status": "failed",
            "error": "the run did not finish",
            "metrics": {},
        }
        write_json(self._path, self.data)

    def complete(self, metrics: dict[str, Any]) -> None:
        del self.data["error"]
        self._finish(status="completed", metrics=metrics)

    def fail(self, error: BaseException) -> None:
        text = redact(str(error)).strip()[:500]
        name = type(error).__name__
        self._finish(status="failed", error=f"{name}: {text}" if text else name)

    def _finish(self, **changes: Any) -> None:
        self.data |= {**changes, "finished_at": _now()}
        write_json(self._path, self.data)


def installed_versions() -> dict[str, str]:
    versions = {"artifish": __version__, "python": platform.python_version()}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue  # optional; its absence is visible in the manifest
    return versions


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
