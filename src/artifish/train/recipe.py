"""Training recipes: one strict YAML file that fully describes a run.

The defaults encode what is widely reported to work for LoRA fine-tuning, so a
recipe normally names a model, a dataset and an output directory and little
else. Paths inside a recipe are relative to the working directory; only
``extends`` is relative to the recipe file.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from artifish.errors import ConfigError
from artifish.fsio import sha256_text

#: Attention *and* MLP projections. Adapting only one of the two groups learns
#: measurably less ("LoRA Without Regret", Thinking Machines Lab, 2025).
ALL_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

HUB_PREFIX = "hub:"


class _Strict(BaseModel):
    # A misspelt key that silently trains with a default wastes a whole run.
    model_config = ConfigDict(extra="forbid", frozen=True)


class LoraRecipe(_Strict):
    # 16-32 is the useful range for most datasets: more rank also forgets more
    # of what the base model knew.
    rank: int = Field(default=16, ge=1, le=512)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(default_factory=lambda: list(ALL_PROJECTIONS), min_length=1)


class TrainingRecipe(_Strict):
    epochs: float = Field(default=3.0, gt=0)
    # About ten times what full fine-tuning would use.
    learning_rate: float = Field(default=1.5e-4, gt=0)
    batch_size: int = Field(default=2, ge=1)
    grad_accum: int = Field(default=4, ge=1)
    max_length: int = Field(default=4096, ge=8, description="Tokens kept per example.")
    warmup: float = Field(
        default=0.05, ge=0, description="Below 1: fraction of all steps. Otherwise: steps."
    )
    scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    seed: int = Field(default=42, ge=0)
    # Packing fills every row to max_length. With a large vocabulary the logits
    # of a full row are several gigabytes, so it is opt-in.
    packing: bool = False
    gradient_checkpointing: bool = True
    train_on: Literal["assistant", "all"] = "assistant"


class Recipe(_Strict):
    base_model: str = Field(min_length=1, description="Hugging Face id or local directory.")
    dataset: str = Field(min_length=1, description="A .jsonl or .csv file, or hub:org/name.")
    eval_dataset: str | None = None
    output_dir: Path
    backend: Literal["peft", "unsloth"] = "peft"
    quantization: Literal["none", "4bit"] = "none"
    lora: LoraRecipe = Field(default_factory=LoraRecipe)
    training: TrainingRecipe = Field(default_factory=TrainingRecipe)

    @model_validator(mode="after")
    def _packing_needs_peft(self) -> Recipe:
        if self.backend == "unsloth" and self.training.packing:
            raise ValueError("training.packing is only supported with backend: peft")
        return self

    @property
    def adapter_dir(self) -> Path:
        return self.output_dir / "adapter"

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "run.json"

    def resolved(self) -> dict[str, Any]:
        """The recipe with every default filled in, as stored in ``run.json``."""
        return self.model_dump(mode="json")

    def sha256(self) -> str:
        return sha256_text(json.dumps(self.resolved(), sort_keys=True))


def load_recipe(path: Path | str, overrides: Iterable[str] = ()) -> Recipe:
    """Read a recipe, following ``extends`` and applying ``key=value`` overrides."""
    path = Path(path)
    merged = _read(path, seen=())
    for override in overrides:
        _apply_override(merged, override)
    try:
        return Recipe.model_validate(merged)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'recipe'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise ConfigError(f"{path}: invalid recipe: {problems}") from None


def _read(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    real = path.resolve()
    if real in seen:
        chain = " -> ".join(p.name for p in (*seen, real))
        raise ConfigError(f"{path}: recipes extend each other in a cycle: {chain}")
    if not path.is_file():
        origin = f" (extended by {seen[-1]})" if seen else ""
        raise ConfigError(f"recipe not found: {path}{origin}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f":{mark.line + 1}" if mark else ""
        raise ConfigError(f"{path}{where}: not valid YAML") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    if not isinstance(parent, str) or not parent:
        raise ConfigError(f"{path}: 'extends' must be a path to another recipe")
    return _merge(_read(path.parent / parent, (*seen, real)), raw)


def _merge(base: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in child.items():
        current = out.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            out[key] = _merge(current, value)
        else:
            out[key] = value
    return out


def _apply_override(raw: dict[str, Any], override: str) -> None:
    dotted, equals, text = override.partition("=")
    keys = dotted.strip().split(".")
    if not equals or not all(keys):
        raise ConfigError(f"--set {override}: expected key=value, for example training.epochs=1")
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ConfigError(f"--set {dotted}: the value is not valid YAML") from None
    target = raw
    for key in keys[:-1]:
        child = target.get(key)
        target[key] = dict(child) if isinstance(child, Mapping) else {}
        target = target[key]
    target[keys[-1]] = value
