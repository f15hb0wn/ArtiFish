"""Load tokenizers and base models, and name what can go wrong with the hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from artifish.deps import require
from artifish.errors import ConfigError


def hub_errors(*also: type[Exception]) -> tuple[type[Exception], ...]:
    """What the installed hub client raises for network and server failures, and ``also``.

    The HTTP library underneath differs between versions, and its connection
    errors can escape unwrapped. The client's own error derives from that
    library's base class and from OSError, which together cover everything.
    """
    errors = require("huggingface_hub.errors", extra="hub")
    bases: tuple[type[Exception], ...] = errors.HfHubHTTPError.__bases__
    return (*bases, *also)


def load_tokenizer(source: str | Path, token: str | None = None) -> Any:
    transformers = require("transformers", extra="train")
    try:
        return transformers.AutoTokenizer.from_pretrained(str(source), token=token)
    except hub_errors(ValueError) as exc:
        raise ConfigError(f"cannot load the tokenizer of {source}: {_summary(exc)}") from exc


def load_base_config(source: str, token: str | None = None) -> Any:
    transformers = require("transformers", extra="train")
    try:
        return transformers.AutoConfig.from_pretrained(source, token=token)
    except hub_errors(ValueError) as exc:
        raise ConfigError(f"cannot load the model {source}: {_summary(exc)}") from exc


def load_base_model(source: str, token: str | None = None, **options: Any) -> Any:
    transformers = require("transformers", extra="train")
    try:
        return transformers.AutoModelForCausalLM.from_pretrained(source, token=token, **options)
    except hub_errors(ValueError) as exc:
        raise ConfigError(f"cannot load the model {source}: {_summary(exc)}") from exc


def _summary(exc: Exception) -> str:
    """The first line; the libraries append paragraphs of generic advice."""
    return next((line for line in str(exc).splitlines() if line.strip()), type(exc).__name__)
