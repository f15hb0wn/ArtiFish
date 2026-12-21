"""Estimate how much KV cache a full-length request needs.

``max_model_len`` is a promise about one request, not about capacity: the cache
that has to hold it is whatever GPU memory the weights leave over. This module
turns ``config.json`` into numbers early enough to change the plan. It is an
estimate; vLLM prints the exact figure when it starts.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from artifish.errors import ConfigError

GIB = 1024**3

# float32 checkpoints are served in 16 bit, so their cache is 16 bit too.
_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 2, "auto": 2}

# Runtime, activations and compiled graphs. Real values vary with the model and
# batch settings; it is deliberately not presented as a measurement.
_OVERHEAD_GIB = 2.0

# Keys that mean part of the state is not a plain per-token attention cache.
_RECURRENT_KEYS = (
    "mamba_d_state",
    "ssm_cfg",
    "state_size",
    "linear_attn_config",
    "attn_type_list",
    "layers_block_type",
    "block_types",
    "rwkv_hidden_size",
)


@dataclass(frozen=True, slots=True)
class KVEstimate:
    """Cache need of one request, or the reason it cannot be estimated."""

    bytes_per_token: int = 0
    max_model_len: int = 0
    unsupported: str | None = None

    @property
    def gib_per_request(self) -> float:
        return self.bytes_per_token * self.max_model_len / GIB

    def requests_that_fit(self, cache_gib: float) -> float:
        return max(0.0, cache_gib) / self.gib_per_request


def find_model_config(model: str) -> dict[str, Any] | None:
    """Read ``config.json`` from a local model or the Hugging Face cache; never downloads."""
    folder = model_folder(model)
    if folder is None or not (folder / "config.json").is_file():
        return None
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{folder / 'config.json'}: cannot be read as JSON") from exc
    if not isinstance(config, dict):
        raise ConfigError(f"{folder / 'config.json'}: expected an object")
    return config


def model_folder(model: str) -> Path | None:
    """Where the model's files are on this machine, if they are."""
    local = Path(model).expanduser()
    if local.is_dir():
        return local
    repo = hf_cache_dir() / f"models--{model.replace('/', '--')}"
    try:
        revision = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    snapshot = repo / "snapshots" / revision
    return snapshot if snapshot.is_dir() else None


def hf_cache_dir() -> Path:
    """The hub cache directory, resolved the way huggingface_hub resolves it."""
    if cache := os.environ.get("HF_HUB_CACHE"):
        return Path(cache).expanduser()
    home = os.environ.get("HF_HOME") or os.path.join(  # noqa: PTH118
        os.environ.get("XDG_CACHE_HOME") or "~/.cache", "huggingface"
    )
    return Path(home).expanduser() / "hub"


def weights_gib(model: str) -> float | None:
    """Size of the weight files on disk, which is what they occupy when loaded as stored."""
    folder = model_folder(model)
    if folder is None:
        return None
    # Some repositories ship the same weights again in a second layout.
    files = list(folder.glob("model*.safetensors")) or list(folder.glob("*.safetensors"))
    size = sum(file.stat().st_size for file in files)
    return size / GIB if size else None


def context_limit(config: dict[str, Any]) -> int | None:
    """The longest context the model declares."""
    limit = _text_config(config).get("max_position_embeddings")
    return limit if isinstance(limit, int) and limit > 0 else None


def estimate(config: dict[str, Any], max_model_len: int | None = None) -> KVEstimate:
    """Per-request KV cache for a model with ordinary full attention."""
    text = _text_config(config)
    length = max_model_len or context_limit(config)
    if length is None:
        return KVEstimate(unsupported="max_model_len is unknown; set it")
    if reason := _unsupported(text, length):
        return KVEstimate(unsupported=reason)
    layers = text.get("num_hidden_layers")
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads") or heads
    hidden = text.get("hidden_size")
    head_dim = text.get("head_dim") or (hidden // heads if hidden and heads else None)
    if not (layers and kv_heads and head_dim):
        return KVEstimate(unsupported="config.json lacks the layer or attention head counts")
    dtype = str(text.get("dtype") or text.get("torch_dtype") or config.get("dtype") or "auto")
    width = _DTYPE_BYTES.get(dtype.removeprefix("torch."))
    if width is None:
        return KVEstimate(unsupported=f"unknown dtype {dtype}")
    # One key and one value vector per KV head and layer.
    return KVEstimate(2 * layers * kv_heads * head_dim * width, length)


def cache_budget_gib(
    memory_gib: float, weights: float, utilization: float | None, *, gpus: int = 1
) -> float:
    """Memory left for the cache across ``gpus`` after weights and a nominal overhead."""
    return gpus * (memory_gib * (utilization or 1.0) - _OVERHEAD_GIB) - weights


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    """Multimodal models nest the language model's settings."""
    nested = config.get("text_config")
    return {**config, **nested} if isinstance(nested, dict) else config


def _unsupported(text: dict[str, Any], length: int) -> str | None:
    if text.get("kv_lora_rank"):
        return "the model uses latent (MLA) attention, whose cache is compressed"
    if any(text.get(key) for key in _RECURRENT_KEYS):
        return "the model is a hybrid with recurrent or linear-attention layers"
    kinds = set(text.get("layer_types") or ())
    if other := sorted(kinds - {"full_attention", "attention"}):
        return f"the model mixes attention types ({', '.join(map(str, other))})"
    window = text.get("sliding_window")
    # Many configs carry a window that use_sliding_window: false switches off.
    active = not kinds and text.get("use_sliding_window") is not False
    if window and active and int(window) < length:
        return f"the model uses a sliding window of {window} tokens"
    return None
