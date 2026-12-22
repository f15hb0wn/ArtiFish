"""Lazy imports for optional extras.

Heavy libraries are imported inside the function that needs them, never at
module import, so ``artifish --help`` and the data tools work without a GPU
stack installed.
"""

from __future__ import annotations

import importlib
from typing import Any

from artifish.errors import MissingDependencyError


def require(module: str, *, extra: str) -> Any:
    """Import ``module`` or explain which extra provides it."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        # A missing *transitive* module is a broken install, not a missing extra.
        root = module.split(".", maxsplit=1)[0]
        if exc.name is not None and exc.name.split(".", maxsplit=1)[0] != root:
            raise
        raise MissingDependencyError(
            f"'{root}' is not installed. Install it with: pip install 'artifish[{extra}]'"
        ) from exc
