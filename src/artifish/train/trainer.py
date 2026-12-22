"""Train a LoRA adapter from a recipe.

The labels come from :mod:`artifish.train.masking`, so the plain transformers
``Trainer`` is all that is needed: nothing downstream re-templates or re-masks
the data. A run writes ``adapter/`` and ``run.json``; merged weights are only
ever produced by the separate merge command.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from artifish.deps import require
from artifish.errors import ArtifishError, ConfigError, DataError
from artifish.fsio import apply_default_modes
from artifish.train.datasource import LoadedDataset, load_dataset
from artifish.train.loading import load_base_model, load_tokenizer
from artifish.train.manifest import RunManifest, read_manifest
from artifish.train.masking import IGNORE_INDEX, Row, encode_examples, pack_rows
from artifish.train.preflight import checkpoints
from artifish.train.recipe import Recipe

log = logging.getLogger(__name__)

_SCHEDULERS = {"cosine": "cosine", "linear": "linear", "constant": "constant_with_warmup"}


def import_backend(recipe: Recipe) -> None:
    """Import the training libraries, or say which extra provides them.

    Unsloth patches transformers and has to be imported before it, so this
    runs before anything else touches either.
    """
    if recipe.backend == "unsloth":
        require("unsloth", extra="unsloth")
    for module in ("torch", "transformers", "peft"):
        require(module, extra="train")
    if recipe.quantization == "4bit":
        require("bitsandbytes", extra="qlora")


def run(recipe: Recipe, *, token: str | None = None, resume: bool = False) -> dict[str, Any]:
    """Train and return the contents of ``run.json``."""
    import_backend(recipe)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ConfigError("training uses one GPU; start it without torchrun or accelerate launch")
    if recipe.adapter_dir.exists():
        raise ConfigError(f"{recipe.adapter_dir} already exists; choose another output_dir")
    train = load_dataset(recipe.dataset, token=token)
    held_out = load_dataset(recipe.eval_dataset, token=token) if recipe.eval_dataset else None
    checkpoint = _checkpoint(recipe, train, resume=resume)

    manifest = RunManifest(recipe, train, held_out)
    try:
        metrics = _train(recipe, train, held_out, checkpoint, token)
    except BaseException as exc:  # an interrupted run has to be recorded as well
        manifest.fail(exc)
        raise
    manifest.complete(metrics)
    return manifest.data


def _checkpoint(recipe: Recipe, train: LoadedDataset, *, resume: bool) -> Path | None:
    """The checkpoint to continue from, after making sure it belongs to this recipe."""
    found = checkpoints(recipe)
    if not resume:
        if found:
            raise ConfigError(
                f"{recipe.checkpoint_dir} holds checkpoints of an unfinished run; continue it "
                "with --resume or choose another output_dir"
            )
        return None
    if not found:
        raise ConfigError(f"nothing to resume: no checkpoint in {recipe.checkpoint_dir}")
    previous = read_manifest(recipe)
    current = recipe.resolved()
    # Resuming skips the batches already seen, which is only right when they
    # are the same batches and the same weights.
    changed = [
        key
        for key in ("base_model", "lora", "training", "quantization")
        if (previous.get("recipe") or {}).get(key) != current[key]
    ]
    if (previous.get("dataset") or {}).get("sha256") != train.sha256:
        changed.append("dataset")
    if changed:
        raise ConfigError(
            f"cannot resume: {', '.join(changed)} changed since the checkpoint was written; "
            "restore the original or start in another output_dir"
        )
    return found[-1]


def _train(
    recipe: Recipe,
    train: LoadedDataset,
    held_out: LoadedDataset | None,
    checkpoint: Path | None,
    token: str | None,
) -> dict[str, Any]:
    import transformers

    tokenizer = load_tokenizer(recipe.base_model, token)
    train_rows = _encode(recipe, train, tokenizer)
    eval_rows = _encode(recipe, held_out, tokenizer) if held_out else None

    transformers.set_seed(recipe.training.seed)
    model = (_load_unsloth if recipe.backend == "unsloth" else _load_peft)(recipe, token)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("training %s parameters on %d rows", f"{trainable:,}", len(train_rows))

    trainer = transformers.Trainer(
        model=model,
        args=_training_arguments(recipe, evaluate=eval_rows is not None),
        train_dataset=_as_dataset(train_rows, recipe),
        eval_dataset=_as_dataset(eval_rows, recipe) if eval_rows else None,
        data_collator=_collator(recipe, _pad_id(tokenizer)),
        callbacks=[_progress_callback()],
    )
    trainer.remove_callback(transformers.PrinterCallback)  # prints to stdout
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    metrics = {
        "train_loss": result.training_loss,
        "steps": trainer.state.global_step,
        "rows": len(train_rows),
        "trainable_parameters": trainable,
        "runtime_s": round(result.metrics.get("train_runtime", 0.0), 1),
    }
    if eval_rows:
        metrics["eval_loss"] = trainer.evaluate()["eval_loss"]
    for name in ("train_loss", "eval_loss"):
        if name in metrics and not math.isfinite(metrics[name]):
            raise ArtifishError(f"{name} is {metrics[name]}; the adapter was not saved")
    _save_adapter(trainer.model, tokenizer, recipe)
    return metrics


# --- data ---------------------------------------------------------------------


def _encode(recipe: Recipe, data: LoadedDataset, tokenizer: Any) -> list[Row]:
    limit = recipe.training.max_length
    encoded = encode_examples(
        data.examples, tokenizer, max_length=limit, train_on=recipe.training.train_on
    )
    if encoded.untrainable:
        shown = ", ".join(str(i + 1) for i in encoded.untrainable[:5])
        raise DataError(
            f"{data.path}: {len(encoded.untrainable)} example(s) have nothing to learn within "
            f"max_length {limit} (first: {shown}); a batch of them would have an undefined loss. "
            "Raise training.max_length or remove them"
        )
    return encoded.rows


def _as_dataset(rows: Sequence[Row], recipe: Recipe) -> list[Any]:
    if recipe.training.packing:
        return pack_rows(rows, recipe.training.max_length)
    return list(rows)


def _pad_id(tokenizer: Any) -> int:
    # Any id will do: padding is masked out of both attention and loss.
    for candidate in (tokenizer.pad_token_id, tokenizer.eos_token_id):
        if candidate is not None:
            return int(candidate)
    return 0


def _collator(recipe: Recipe, pad_id: int) -> Callable[[list[Any]], dict[str, Any]]:
    if recipe.training.packing:
        return lambda bins: collate_packed([row for group in bins for row in group])
    return lambda rows: collate_padded(rows, pad_id)


def collate_padded(rows: Sequence[Row], pad_id: int) -> dict[str, Any]:
    import torch

    width = max(len(row.input_ids) for row in rows)

    def pad(values: list[int], fill: int) -> list[int]:
        return values + [fill] * (width - len(values))

    return {
        "input_ids": torch.tensor([pad(r.input_ids, pad_id) for r in rows]),
        "attention_mask": torch.tensor([pad([1] * len(r.input_ids), 0) for r in rows]),
        "labels": torch.tensor([pad(r.labels, IGNORE_INDEX) for r in rows]),
    }


def collate_packed(rows: Sequence[Row]) -> dict[str, Any]:
    """Join rows into one sequence that keeps them apart.

    Positions restart at every row; with no attention mask given, transformers
    turns that into a mask that stops rows from attending to each other.
    """
    import torch

    ids = [token for row in rows for token in row.input_ids]
    labels = [label for row in rows for label in (IGNORE_INDEX, *row.labels[1:])]
    positions = [position for row in rows for position in range(len(row.input_ids))]
    return {
        "input_ids": torch.tensor([ids]),
        "labels": torch.tensor([labels]),
        "position_ids": torch.tensor([positions]),
    }


# --- model --------------------------------------------------------------------


def _load_peft(recipe: Recipe, token: str | None) -> Any:
    import peft
    import torch
    import transformers

    options: dict[str, Any] = {"dtype": _dtype()}
    if torch.cuda.is_available():
        # Never "auto": it moves layers that do not fit to the CPU without
        # failing, which 4-bit training cannot use and which is very slow.
        options["device_map"] = {"": 0}
    if recipe.quantization == "4bit":
        if not torch.cuda.is_available():
            raise ConfigError("quantization: 4bit needs a CUDA GPU; none is available")
        options["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=options["dtype"],
        )
    model = load_base_model(recipe.base_model, token, **options)
    # Besides wasting memory, a cache switches off the separation of packed rows.
    model.config.use_cache = False
    _require_modules(model, recipe.lora.target_modules)
    if recipe.quantization == "4bit":
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            task_type="CAUSAL_LM",
            r=recipe.lora.rank,
            lora_alpha=recipe.lora.alpha,
            lora_dropout=recipe.lora.dropout,
            target_modules=list(recipe.lora.target_modules),
            bias="none",
        ),
    )


def _load_unsloth(recipe: Recipe, token: str | None) -> Any:
    """Load through Unsloth. Its signature is checked, but this needs a CUDA GPU to run."""
    from unsloth import FastLanguageModel

    checkpointing = "unsloth" if recipe.training.gradient_checkpointing else False
    model, _ = FastLanguageModel.from_pretrained(
        model_name=recipe.base_model,
        max_seq_length=recipe.training.max_length,
        dtype=None,
        load_in_4bit=recipe.quantization == "4bit",
        # Otherwise the adapter names a prequantized copy as its base model.
        use_exact_model_name=True,
        token=token,
        device_map={"": 0},
        use_gradient_checkpointing=checkpointing,
        random_state=recipe.training.seed,
    )
    _require_modules(model, recipe.lora.target_modules)
    return FastLanguageModel.get_peft_model(
        model,
        r=recipe.lora.rank,
        lora_alpha=recipe.lora.alpha,
        lora_dropout=recipe.lora.dropout,
        target_modules=list(recipe.lora.target_modules),
        bias="none",
        use_gradient_checkpointing=checkpointing,
        random_state=recipe.training.seed,
    )


def _require_modules(model: Any, wanted: Sequence[str]) -> None:
    """PEFT only complains when *no* name matches; a partial match trains less than asked."""
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    absent = [name for name in wanted if name.rsplit(".", 1)[-1] not in present]
    if absent:
        import torch

        linear = {
            name.rsplit(".", 1)[-1]
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        raise ConfigError(
            f"the model has no module named {', '.join(absent)}; set lora.target_modules from "
            f"its linear layers: {', '.join(sorted(linear))}"
        )


def _dtype() -> Any:
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _training_arguments(recipe: Recipe, *, evaluate: bool) -> Any:
    import torch
    import transformers

    training = recipe.training
    dtype = _dtype()
    options: dict[str, Any] = {
        "output_dir": str(recipe.checkpoint_dir),
        "num_train_epochs": training.epochs,
        "per_device_train_batch_size": training.batch_size,
        "per_device_eval_batch_size": training.batch_size,
        "gradient_accumulation_steps": training.grad_accum,
        "learning_rate": training.learning_rate,
        "lr_scheduler_type": _SCHEDULERS[training.scheduler],
        "warmup_steps": training.warmup,
        "seed": training.seed,
        "bf16": dtype == torch.bfloat16,
        "fp16": dtype == torch.float16,
        "logging_steps": 10,
        "logging_first_step": True,
        "logging_nan_inf_filter": False,  # hiding a broken loss wastes the rest of the run
        # Ten checkpoints per run whatever its length, keeping the last two.
        "save_strategy": "steps",
        "save_steps": 0.1,
        "save_total_limit": 2,
        "eval_strategy": "epoch" if evaluate else "no",
        "prediction_loss_only": True,
        "remove_unused_columns": False,  # rows are already in their final form
        "report_to": "none",  # never send run data to a tracking service unasked
        "disable_tqdm": True,
        "dataloader_pin_memory": torch.cuda.is_available(),
    }
    if recipe.backend == "peft" and training.gradient_checkpointing:
        # Renamed within transformers 5; the reentrant variant would not
        # propagate gradients through a frozen base model.
        known = inspect.signature(transformers.TrainingArguments).parameters
        prefix = "activation" if "activation_checkpointing" in known else "gradient"
        options[f"{prefix}_checkpointing"] = True
        options[f"{prefix}_checkpointing_kwargs"] = {"use_reentrant": False}
    arguments = transformers.TrainingArguments(**options)
    if arguments.n_gpu > 1:
        # With several visible GPUs the trainer would wrap the model in
        # DataParallel, which a model pinned to one GPU does not survive.
        log.warning("%d GPUs are visible; training uses the first", arguments.n_gpu)
        arguments._n_gpu = 1
    return arguments


def _progress_callback() -> Any:
    import transformers

    class Progress(transformers.TrainerCallback):  # type: ignore[misc]
        """Report on stderr through logging, and stop as soon as the loss breaks."""

        def on_log(
            self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **_: Any
        ) -> None:
            values = {k: v for k, v in (logs or {}).items() if k in {"loss", "eval_loss"}}
            for name, value in values.items():
                log.info("step %d/%d %s %.4f", state.global_step, state.max_steps, name, value)
                if not math.isfinite(value):
                    raise ArtifishError(
                        f"{name} became {value} at step {state.global_step}; lower "
                        "training.learning_rate and check the data for damaged examples"
                    )

    return Progress()


def _save_adapter(model: Any, tokenizer: Any, recipe: Recipe) -> None:
    """Write next to the target and rename, so ``adapter/`` is complete or absent."""
    partial = recipe.output_dir / ".adapter.partial"
    shutil.rmtree(partial, ignore_errors=True)
    # Embeddings are not trained; the default would ask the hub about them.
    model.save_pretrained(str(partial), save_embedding_layers=False)
    tokenizer.save_pretrained(str(partial))
    apply_default_modes(partial)
    partial.replace(recipe.adapter_dir)
