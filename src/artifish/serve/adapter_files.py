"""Read and check a LoRA adapter directory before a server sees it.

A server that receives the wrong files fails late and vaguely, or worse, serves
something other than what was evaluated. Everything here is decided from the
files alone, so it works on a machine without a GPU.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from artifish.errors import ConfigError
from artifish.fsio import sha256_file

CONFIG_FILE = "adapter_config.json"
WEIGHTS_FILE = "adapter_model.safetensors"

# PEFT features the vLLM adapter loader refuses.
_UNSUPPORTED_FLAGS = ("use_dora", "lora_bias", "use_qalora", "layer_replication", "use_bdlora")
_HEAD_MODULES = {"classifier", "score"}


@dataclass(frozen=True, slots=True)
class AdapterInfo:
    """What a server needs to know about an adapter."""

    path: Path
    rank: int
    base_model: str | None


def read_adapter(path: Path | str) -> AdapterInfo:
    """Validate a PEFT adapter directory and return its rank and base model.

    The rank includes per-module overrides, because the server sizes its slots
    for the largest one.
    """
    folder = Path(path).expanduser()
    if not folder.is_dir():
        raise ConfigError(f"adapter directory not found: {folder}")
    _reject_merged_weights(folder)
    config = _read_config(folder / CONFIG_FILE)
    if not (folder / WEIGHTS_FILE).is_file():
        raise ConfigError(
            f"{folder}: {WEIGHTS_FILE} is missing. Pickle checkpoints (.bin, .pt) are not "
            "accepted because loading one can run code; save the adapter as safetensors"
        )
    _reject_unsupported(folder, config)
    ranks: list[Any] = [config.get("r"), *(config.get("rank_pattern") or {}).values()]
    if not all(type(rank) is int and rank > 0 for rank in ranks):
        raise ConfigError(f"{folder / CONFIG_FILE}: 'r' must be a positive integer")
    base = config.get("base_model_name_or_path")
    return AdapterInfo(folder.resolve(), max(ranks), str(base) if base else None)


def adapter_digest(path: Path) -> str:
    """Identify the adapter by content.

    The config is included: changing only ``lora_alpha`` changes every answer.
    """
    digest = hashlib.sha256()
    for name in (CONFIG_FILE, WEIGHTS_FILE):
        digest.update(sha256_file(path / name).encode("ascii"))
    return digest.hexdigest()


def same_base_model(adapter_base: str, served: str) -> bool:
    """Whether two references name the same base model.

    Training often uses a local copy of what is served by its hub id, so when
    either side is a path only the final component can be compared.
    """
    left, right = _hub_id(adapter_base), _hub_id(served)
    if left.casefold() == right.casefold():
        return True
    if _is_path(left) or _is_path(right):
        return _basename(left) == _basename(right)
    return False


def _reject_merged_weights(folder: Path) -> None:
    if any(folder.glob("model-*-of-*.safetensors")) or (folder / "model.safetensors").is_file():
        raise ConfigError(
            f"{folder} contains full model weights, not an adapter. Serve it as the model, or "
            "point at the adapter directory written by training"
        )
    if not (folder / CONFIG_FILE).is_file():
        nested = folder / "adapter"
        hint = f"; did you mean {nested}?" if (nested / CONFIG_FILE).is_file() else ""
        raise ConfigError(f"{folder} is not a LoRA adapter: {CONFIG_FILE} is missing{hint}")


def _read_config(file: Path) -> dict[str, Any]:
    try:
        config = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{file}: cannot be read as JSON ({type(exc).__name__})") from exc
    if not isinstance(config, dict):
        raise ConfigError(f"{file}: expected an object")
    return config


def _reject_unsupported(folder: Path, config: dict[str, Any]) -> None:
    if str(config.get("peft_type", "LORA")).upper() != "LORA":
        raise ConfigError(f"{folder}: vLLM serves LoRA adapters, not {config['peft_type']}")
    problems = [name for name in _UNSUPPORTED_FLAGS if config.get(name)]
    if config.get("bias", "none") != "none":
        problems.append(f"bias={config['bias']}")
    extra = sorted(set(config.get("modules_to_save") or ()) - _HEAD_MODULES)
    if extra:
        problems.append(f"modules_to_save={','.join(extra)}")
    if problems:
        raise ConfigError(
            f"{folder}: vLLM cannot serve an adapter trained with {'; '.join(problems)}. "
            "Retrain without it, or merge the adapter into its base and serve the result"
        )


def _hub_id(reference: str) -> str:
    """Turn a Hugging Face cache path back into ``org/name``."""
    match = re.search(r"models--([^/\\]+)[/\\]snapshots[/\\]", reference)
    return match.group(1).replace("--", "/", 1) if match else reference.rstrip("/\\")


def _is_path(reference: str) -> bool:
    return (
        reference.startswith(("/", ".", "~"))
        or "\\" in reference
        or reference.count("/") > 1
        or Path(reference).is_dir()
    )


def _basename(reference: str) -> str:
    return re.split(r"[/\\]", reference)[-1].casefold()
