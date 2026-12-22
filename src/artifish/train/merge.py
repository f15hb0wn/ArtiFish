"""Bake an adapter into its base model.

Only for places that cannot load an adapter, such as an air-gapped machine that
receives a single directory. Everywhere else, serve the adapter next to the
base model: it is a few megabytes, and removing it is an instant rollback.
"""

from __future__ import annotations

import inspect
import json
import shutil
from pathlib import Path
from typing import Any

from artifish.deps import require
from artifish.errors import ConfigError
from artifish.fsio import apply_default_modes
from artifish.train.loading import load_base_config, load_base_model, load_tokenizer


def merge_adapter(
    source: Path, output: Path, *, base: str | None = None, token: str | None = None
) -> Path:
    """Merge the adapter in ``source`` (a run or adapter directory) into ``output``."""
    adapter = find_adapter(source)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ConfigError(f"{output} already exists and is not an empty directory")
    base = base or _recorded_base(adapter)
    _refuse_quantized(load_base_config(base, token), base)

    peft = require("peft", extra="train")
    model = load_base_model(base, token, dtype="auto")
    options: dict[str, Any] = {}
    if "strict_adapter_check" in inspect.signature(peft.PeftModel.from_pretrained).parameters:
        # A partly matching adapter would otherwise merge partly, with a warning.
        options["strict_adapter_check"] = "error"
    try:
        # Merging adds the delta once, so doing it in the base's own precision is fine.
        merged = peft.PeftModel.from_pretrained(model, str(adapter), **options).merge_and_unload(
            safe_merge=True
        )
    except (RuntimeError, ValueError) as exc:
        raise ConfigError(f"the adapter {adapter} does not fit the model {base}: {exc}") from exc

    partial = output.with_name(f".{output.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    merged.save_pretrained(str(partial))
    load_tokenizer(adapter if _has_tokenizer(adapter) else base, token).save_pretrained(
        str(partial)
    )
    apply_default_modes(partial)
    if output.exists():
        output.rmdir()
    partial.replace(output)
    return output


def find_adapter(source: Path) -> Path:
    for candidate in (source, source / "adapter"):
        if (candidate / "adapter_config.json").is_file():
            return candidate
    raise ConfigError(f"{source}: no adapter_config.json here or in {source / 'adapter'}")


def _recorded_base(adapter: Path) -> str:
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base = config.get("base_model_name_or_path")
    if not base:
        raise ConfigError(f"{adapter} does not say which base model it belongs to; pass --base")
    return str(base)


def _refuse_quantized(config: Any, base: str) -> None:
    if getattr(config, "quantization_config", None):
        raise ConfigError(
            f"{base} is quantized: merging would round the adapter away. Pass --base with the "
            "original full-precision model; an adapter trained with QLoRA fits it"
        )


def _has_tokenizer(directory: Path) -> bool:
    return (directory / "tokenizer_config.json").is_file()
