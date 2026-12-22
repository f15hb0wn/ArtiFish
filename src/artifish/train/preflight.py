"""Find the mistakes that ruin a training run before spending GPU hours on it.

Works on a laptop with only the core dependencies; what then cannot be known,
such as exact token counts, is estimated and labelled as an estimate.
"""

from __future__ import annotations

import importlib.util
import math
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from artifish.data.schema import Example
from artifish.errors import ArtifishError
from artifish.train.datasource import load_dataset
from artifish.train.manifest import read_manifest
from artifish.train.masking import Encoded, encode_examples, pack_rows
from artifish.train.recipe import ALL_PROJECTIONS, Recipe

# Logs, code and identifiers tokenise worse than prose; three characters per
# token errs towards reporting an example as too long.
_CHARS_PER_TOKEN = 3
_DISK_REQUIRED = 200 * 1024**2
_DISK_WANTED = 5 * 1024**3
_GIB = 1024**3


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": not self.errors, **asdict(self)}


def inspect_recipe(recipe: Recipe, *, token: str | None = None, resume: bool = False) -> Report:
    """Run every check and collect the findings instead of stopping at the first."""
    report = Report()
    _check_recipe(recipe, report)
    _check_output(recipe, report, resume=resume)
    _check_hardware(recipe, report)
    train = _load(recipe.dataset, "dataset", report, token)
    held_out = _load(recipe.eval_dataset, "eval_dataset", report, token)
    if train and held_out:
        _check_overlap(train, held_out, report)
    tokenizer = _tokenizer(recipe, report, token)
    for name, examples in (("dataset", train), ("eval_dataset", held_out)):
        if not examples:
            continue
        rows = _check_lengths(name, examples, recipe, tokenizer, report)
        if name == "dataset" and rows:
            _add_steps(recipe, rows, report)
    return report


def training_steps(recipe: Recipe, rows: int) -> tuple[int, int]:
    """Optimizer steps per epoch and in total, counted the way the trainer does."""
    batches = math.ceil(rows / recipe.training.batch_size)
    per_epoch = max(1, math.ceil(batches / recipe.training.grad_accum))
    return per_epoch, math.ceil(recipe.training.epochs * per_epoch)


def checkpoints(recipe: Recipe) -> list[Path]:
    """Checkpoints of an unfinished run, oldest first."""
    found = [p for p in recipe.checkpoint_dir.glob("checkpoint-*") if p.name[11:].isdigit()]
    return sorted(found, key=lambda p: int(p.name[11:]))


# --- individual checks -------------------------------------------------------


def _check_recipe(recipe: Recipe, report: Report) -> None:
    lora, training = recipe.lora, recipe.training
    missing = [name for name in ALL_PROJECTIONS if name not in lora.target_modules]
    if missing:
        report.warnings.append(
            f"lora.target_modules leaves out {', '.join(missing)}; adapting only part of the "
            "attention and MLP projections learns less for the same data"
        )
    if lora.rank > 32:
        report.warnings.append(
            f"lora.rank {lora.rank} is above 32: more rank also forgets more of the base model; "
            "check general ability, not only your own task, before serving it"
        )
    if training.learning_rate > 5e-4:
        report.warnings.append(
            f"learning_rate {training.learning_rate:g} is high even for LoRA; 1e-4 to 2e-4 is usual"
        )
    elif training.learning_rate < 5e-5:
        report.warnings.append(
            f"learning_rate {training.learning_rate:g} suits full fine-tuning; LoRA usually needs "
            "about ten times more (1e-4 to 2e-4)"
        )
    if training.packing:
        report.warnings.append(
            "packing fills every row to max_length: expect a much higher memory peak when the "
            "vocabulary is large; lower batch_size or max_length if the run dies"
        )
    if training.train_on == "all":
        report.warnings.append(
            "train_on: all also teaches the model to write user and system messages"
        )
    if recipe.eval_dataset is None:
        report.warnings.append("no eval_dataset: overfitting will not be visible during training")


def _check_output(recipe: Recipe, report: Report, *, resume: bool) -> None:
    out = recipe.output_dir
    if out.exists() and not out.is_dir():
        report.errors.append(f"output_dir {out} exists and is not a directory")
        return
    if _is_finished(recipe):
        report.errors.append(f"{out} already holds a completed run; choose another output_dir")
    elif checkpoints(recipe) and not resume:
        report.errors.append(
            f"{out} holds checkpoints of an unfinished run; continue it with --resume, "
            "or choose another output_dir"
        )
    parent = next(p for p in (out.absolute(), *out.absolute().parents) if p.is_dir())
    free = shutil.disk_usage(parent).free
    report.stats["free_disk_gib"] = round(free / _GIB, 1)
    if free < _DISK_REQUIRED:
        report.errors.append(f"only {free / _GIB:.2f} GiB free at {parent}")
    elif free < _DISK_WANTED:
        report.warnings.append(
            f"only {free / _GIB:.1f} GiB free at {parent}; checkpoints and model downloads may "
            "not fit"
        )


def _is_finished(recipe: Recipe) -> bool:
    # An adapter is only ever put in place whole, so its presence is enough.
    return recipe.adapter_dir.exists() or read_manifest(recipe).get("status") == "completed"


def _check_hardware(recipe: Recipe, report: Report) -> None:
    four_bit = recipe.quantization == "4bit"
    if four_bit:
        report.notes.append(
            "the 4-bit base is pinned to one GPU: if it does not fit, loading fails instead of "
            "silently moving layers to the CPU, where 4-bit training does not work"
        )
        if _missing("bitsandbytes"):
            report.warnings.append(
                "bitsandbytes is not installed here; training needs pip install 'artifish[qlora]'"
            )
    if recipe.backend == "unsloth" and _missing("unsloth"):
        report.warnings.append("backend: unsloth needs the unsloth package, not installed here")
    if _missing("torch"):
        report.notes.append("torch is not installed here, so the GPU was not checked")
        return
    import torch

    if not torch.cuda.is_available():
        if four_bit or recipe.backend == "unsloth":
            what = "quantization: 4bit" if four_bit else "backend: unsloth"
            report.warnings.append(f"{what} needs a CUDA GPU and none is visible here")
        return
    device = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    report.stats["gpu"] = device.name
    report.stats["gpu_free_gib"] = round(free / _GIB, 1)
    if free < total / 2:
        report.warnings.append(
            f"{(total - free) / _GIB:.1f} of {total / _GIB:.1f} GiB of GPU memory is already in "
            "use; stop model servers and other jobs before training"
        )
    if getattr(device, "is_integrated", False):
        report.warnings.append(
            "this GPU shares memory with the CPU: page cache, downloads and other processes "
            "compete with training, so do not serve or evaluate at the same time"
        )


def _missing(module: str) -> bool:
    return importlib.util.find_spec(module) is None


def _load(spec: str | None, name: str, report: Report, token: str | None) -> list[Example]:
    if spec is None:
        return []
    try:
        examples = load_dataset(spec, token=token).examples
    except ArtifishError as exc:
        report.errors.append(f"{name}: {exc}")
        return []
    report.stats[f"{name}_examples"] = len(examples)
    return examples


def _check_overlap(train: Sequence[Example], held_out: Sequence[Example], report: Report) -> None:
    seen = {_prompt_key(e) for e in train}
    shared = sum(_prompt_key(e) in seen for e in held_out)
    report.stats["eval_overlap"] = shared
    if shared:
        report.warnings.append(
            f"{shared} of {len(held_out)} eval examples have a prompt that is also in the training "
            "set, so the eval loss will look better than the model is"
        )


def _prompt_key(example: Example) -> tuple[str, ...]:
    """What the model is asked, ignoring case and spacing; the answer is left out."""
    messages = example["messages"]
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=0)
    prompt = messages[:last] or messages
    return tuple(
        " ".join(f"{m['role']} {m.get('content') or ''}".casefold().split())
        for m in prompt
        if m["role"] != "system"
    )


def _tokenizer(recipe: Recipe, report: Report, token: str | None) -> Any | None:
    if _missing("transformers"):
        report.warnings.append(
            "transformers is not installed here: token counts are estimates and the chat template "
            "was not checked"
        )
        return None
    from artifish.train.loading import load_tokenizer

    try:
        return load_tokenizer(recipe.base_model, token)
    except ArtifishError as exc:
        # Checking on a machine without network access is legitimate; if the
        # model is really unavailable, 'train run' stops with the same message.
        report.warnings.append(
            f"{exc}; token counts are estimates and the chat template was not checked"
        )
        return None


def _check_lengths(
    name: str, examples: Sequence[Example], recipe: Recipe, tokenizer: Any | None, report: Report
) -> int:
    """Report truncation and return the number of training rows."""
    limit = recipe.training.max_length
    if tokenizer is None:
        return _estimate_lengths(name, examples, limit, report)
    try:
        encoded = encode_examples(
            examples, tokenizer, max_length=limit, train_on=recipe.training.train_on
        )
    except ArtifishError as exc:
        report.errors.append(f"{name}: {exc}")
        return 0
    report.stats[f"{name}_longest_tokens"] = encoded.longest
    if name == "dataset" and tokenizer.model_max_length < limit:
        report.warnings.append(
            f"training.max_length {limit} is more than the {tokenizer.model_max_length} tokens the "
            "tokenizer declares for this model"
        )
    if encoded.untrainable:
        report.errors.append(
            f"{name}: {_which(encoded.untrainable)} no assistant text within the first {limit} "
            "tokens, which would make the loss undefined; raise training.max_length or remove them"
        )
    cut = sorted(set(encoded.truncated) - set(encoded.untrainable))
    if cut:
        report.warnings.append(
            f"{name}: {_which(cut)} assistant text beyond max_length {limit}; that part, including "
            "its end-of-turn token, is not learned"
        )
    if name == "dataset":
        _note_template_effects(encoded, len(examples), tokenizer, report)
        if recipe.training.packing:
            return len(pack_rows(encoded.rows, limit))
    return len(encoded.rows)


def _estimate_lengths(name: str, examples: Sequence[Example], limit: int, report: Report) -> int:
    lengths = [_characters(e["messages"]) // _CHARS_PER_TOKEN for e in examples]
    before_answer = [_characters(_before_first_answer(e)) // _CHARS_PER_TOKEN for e in examples]
    report.stats[f"{name}_longest_tokens_estimate"] = max(lengths)
    hopeless = [i for i, size in enumerate(before_answer) if size >= limit]
    if hopeless:
        report.warnings.append(
            f"{name}: by estimate, {_which(hopeless)} a prompt longer than max_length {limit}, so "
            "nothing of the answer would be learned"
        )
    cut = [i for i, size in enumerate(lengths) if size > limit and i not in set(hopeless)]
    if cut:
        report.warnings.append(f"{name}: by estimate, {_which(cut)} text beyond max_length {limit}")
    return len(examples)


def _before_first_answer(example: Example) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = example["messages"]
    first = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
    return messages[:first]


def _characters(messages: Sequence[dict[str, Any]]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


def _which(indexes: Sequence[int]) -> str:
    shown = ", ".join(str(i + 1) for i in indexes[:5])
    more = f" and {len(indexes) - 5} more" if len(indexes) > 5 else ""
    return f"example {shown} has" if len(indexes) == 1 else f"examples {shown}{more} have"


def _note_template_effects(encoded: Encoded, total: int, tokenizer: Any, report: Report) -> None:
    if encoded.split:
        report.notes.append(
            f"the chat template rewrites earlier turns, so {encoded.split} conversations were "
            f"split into one row per answer ({len(encoded.rows)} rows in all)"
        )
    if encoded.skips_reasoning:
        report.warnings.append(
            f"{encoded.skips_reasoning} of {total} examples have no reasoning although the chat "
            "template has a place for it: the model will learn to answer without thinking"
        )
    if encoded.loses_reasoning:
        report.warnings.append(
            f"{encoded.loses_reasoning} of {total} examples have reasoning that the chat template "
            "leaves out by default, so only their answers will be learned"
        )
    stops: Counter[int] = Counter()
    for row in encoded.rows:
        if not row.cut:
            stops[next(label for label in reversed(row.labels) if label >= 0)] += 1
    for stop, _ in stops.most_common(1):
        if stop != tokenizer.eos_token_id:
            report.notes.append(
                f"answers end with {tokenizer.decode([stop])!r}, which is not the tokenizer's "
                "eos_token; make sure the server stops on it (generation_config.json)"
            )


def _add_steps(recipe: Recipe, rows: int, report: Report) -> None:
    per_epoch, total = training_steps(recipe, rows)
    report.stats |= {"training_rows": rows, "steps_per_epoch": per_epoch, "steps_total": total}
    if total < 20:
        report.warnings.append(f"only {total} optimizer steps in all; expect little to change")
