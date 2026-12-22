"""Describe a vLLM server once and derive its command line from it.

The rules here are the ones that are expensive to learn from a running server:
flags that only work in pairs, limits that must agree with an adapter's files,
and binds that would expose an unauthenticated model. Flag names and accepted
values were checked against vLLM 0.35.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from artifish.config import is_loopback
from artifish.errors import ConfigError
from artifish.serve import kv
from artifish.serve.adapter_files import AdapterInfo, read_adapter, same_base_model
from artifish.serve.endpoint import API_KEY_ENV
from artifish.serve.parsers import REASONING_PARSERS, TOOL_PARSERS

RUNTIME_LORA_ENV = "VLLM_ALLOW_RUNTIME_LORA_UPDATING"

#: vLLM accepts only these values for --max-lora-rank.
LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
_DEFAULT_LORA_RANK = 16

# Options that extra_args must not touch, because a check above depends on them.
_MANAGED_FLAGS = (
    "--host",
    "--port",
    "--uds",
    "--config",
    "--model",
    "--api-key",
    "--hf-token",
    "--ssl-keyfile",
    "--ssl-certfile",
    "--served-model-name",
    "--max-model-len",
    "--gpu-memory-utilization",
    "--device-memory-utilization",
    "--quantization",
    "--tensor-parallel-size",
    "--enable-prefix-caching",
    "--reasoning-parser",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "--enable-lora",
    "--max-loras",
    "--max-lora-rank",
    "--lora-modules",
)
_MANAGED_SHORT_FLAGS = ("-q", "-tp")

_LARGE_CONTEXT = 32768

NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/@-]*$"
Name = Annotated[str, StringConstraints(pattern=NAME_PATTERN)]
Token = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class ServePlan(BaseModel):
    """One vLLM server. Constructing it checks the adapter files it refers to."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1, description="Hub id or local directory of the base model.")
    served_model_name: Name | None = None
    # Loopback by default: vLLM itself listens on every interface.
    host: str = Field(default="127.0.0.1", pattern=r"^[A-Za-z0-9.:\[\]-]+$")
    port: int = Field(default=8000, ge=1, le=65535)
    max_model_len: int | None = Field(default=None, ge=1)
    gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1)
    quantization: Token | None = None
    tensor_parallel_size: int = Field(default=1, ge=1)
    prefix_caching: bool = True
    reasoning_parser: Token | None = None
    #: Turns tool calling on. The two vLLM flags it needs are never emitted apart.
    tool_call_parser: Token | None = None
    lora_modules: dict[Name, Path] = Field(default_factory=dict)
    #: Two slots, so an adapter and the one it replaces can serve side by side.
    max_loras: int = Field(default=2, ge=1)
    max_lora_rank: int | None = None
    #: Allow adapters to be loaded over HTTP, which `artifish adapter promote` needs.
    runtime_lora: bool = False
    allow_base_mismatch: bool = False
    extra_args: tuple[str, ...] = ()

    @field_validator("model")
    @classmethod
    def _model_is_not_a_flag(cls, value: str) -> str:
        if value.startswith("-"):
            raise ValueError("must be a hub id or a directory")
        folder = Path(value).expanduser()
        # A service starts in another directory, so relative paths must not survive.
        return str(folder.resolve()) if folder.is_dir() else value

    @field_validator("lora_modules")
    @classmethod
    def _absolute_lora_paths(cls, value: dict[str, Path]) -> dict[str, Path]:
        resolved = {name: path.expanduser().resolve() for name, path in value.items()}
        for name, path in resolved.items():
            # vLLM parses an item containing a comma as JSON instead of name=path.
            if "," in str(path):
                raise ValueError(f"adapter {name}: the path must not contain a comma")
        return resolved

    @field_validator("max_lora_rank")
    @classmethod
    def _known_rank(cls, value: int | None) -> int | None:
        if value is not None and value not in LORA_RANKS:
            raise ValueError(f"vLLM accepts only {', '.join(map(str, LORA_RANKS))}")
        return value

    @field_validator("extra_args")
    @classmethod
    def _extra_args_stay_clear(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if value and not value[0].startswith("-"):
            raise ValueError("must start with an option such as --seed")
        for arg in value:
            if managed := _managed_flag(arg):
                raise ValueError(
                    f"{arg.split('=')[0]} is controlled by the plan ({managed}); "
                    "use the matching field, VLLM_API_KEY or HF_TOKEN for a secret, a proxy for TLS"
                )
        return value

    @model_validator(mode="after")
    def _adapters_match(self) -> ServePlan:
        if self.served_name in self.lora_modules:
            raise ValueError(f"adapter name '{self.served_name}' is also the base model's name")
        for name, info in self.adapters.items():
            if self.max_lora_rank is not None and info.rank > self.max_lora_rank:
                raise ValueError(
                    f"adapter {name} has rank {info.rank} but max_lora_rank is "
                    f"{self.max_lora_rank}; raise it to {smallest_rank(info.rank)}"
                )
            smallest_rank(info.rank)
            if (
                info.base_model
                and not self.allow_base_mismatch
                and not same_base_model(info.base_model, self.model)
            ):
                raise ValueError(base_mismatch(name, info.base_model, self.model))
        return self

    @cached_property
    def adapters(self) -> dict[str, AdapterInfo]:
        return {name: read_adapter(path) for name, path in self.lora_modules.items()}

    @property
    def served_name(self) -> str:
        """The name clients use for the base model; a bare path is not a useful one."""
        if self.served_model_name:
            return self.served_model_name
        return Path(self.model).name if Path(self.model).is_absolute() else self.model

    @property
    def served_names(self) -> list[str]:
        return [self.served_name, *self.lora_modules]

    @property
    def lora_enabled(self) -> bool:
        return bool(self.lora_modules) or self.runtime_lora

    @property
    def lora_rank(self) -> int:
        """The configured rank limit, or the smallest one that fits every adapter."""
        if self.max_lora_rank is not None:
            return self.max_lora_rank
        needed = [info.rank for info in self.adapters.values()]
        return smallest_rank(max(needed)) if needed else _DEFAULT_LORA_RANK

    @property
    def full_precision(self) -> bool:
        """Whether extra_args make vLLM serve in float32, which doubles its memory use."""
        dtype = ""
        for index, arg in enumerate(self.extra_args):
            flag, _, value = arg.partition("=")
            # argparse accepts a prefix, and the last of several options wins.
            if flag.startswith("--dt") and "--dtype".startswith(flag):
                dtype = value or "".join(self.extra_args[index + 1 : index + 2])
        return dtype in ("float", "float32")

    @property
    def is_private(self) -> bool:
        return is_loopback(self.host)

    @property
    def client_url(self) -> str:
        """Where a client on the same machine finds the server."""
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.host.strip("[]"), self.host)  # noqa: S104
        return f"http://{f'[{host}]' if ':' in host and host[0] != '[' else host}:{self.port}/v1"

    def argv(self, vllm: str = "vllm", *, host: str | None = None) -> list[str]:
        """The exact ``vllm serve`` command. It never contains the API key."""
        args = [vllm, "serve", self.model]
        args += ["--host", host or self.host.strip("[]"), "--port", str(self.port)]
        args += ["--served-model-name", self.served_name]
        if self.max_model_len is not None:
            args += ["--max-model-len", str(self.max_model_len)]
        if self.gpu_memory_utilization is not None:
            args += ["--gpu-memory-utilization", str(self.gpu_memory_utilization)]
        if self.quantization:
            args += ["--quantization", self.quantization]
        if self.tensor_parallel_size > 1:
            args += ["--tensor-parallel-size", str(self.tensor_parallel_size)]
        args.append(
            "--enable-prefix-caching" if self.prefix_caching else "--no-enable-prefix-caching"
        )
        if self.reasoning_parser:
            args += ["--reasoning-parser", self.reasoning_parser]
        if self.tool_call_parser:
            args += ["--enable-auto-tool-choice", "--tool-call-parser", self.tool_call_parser]
        if self.lora_enabled:
            args += ["--enable-lora", "--max-loras", str(self.max_loras)]
            args += ["--max-lora-rank", str(self.lora_rank)]
        if self.lora_modules:
            args += ["--lora-modules", *(f"{n}={p}" for n, p in self.lora_modules.items())]
        return [*args, *self.extra_args]

    def env(self) -> dict[str, str]:
        """Non-secret variables the server needs."""
        return {RUNTIME_LORA_ENV: "True"} if self.runtime_lora else {}

    def command(self) -> str:
        """The command as one line that can be pasted into a shell.

        For an exposed server it refers to the key without containing it, so
        that pasting the line where the key is unset fails instead of starting
        a server that anyone can use.
        """
        env = [f"{name}={shlex.quote(value)}" for name, value in self.env().items()]
        if not self.is_private:
            env.append(f'{API_KEY_ENV}="${{{API_KEY_ENV}:?set the API key first}}"')
        return " ".join([*env, shlex.join(self.argv())])

    def require_key(self, *, key_present: bool) -> None:
        """Refuse to expose a model that anyone on the network could use."""
        if not self.is_private and not key_present:
            raise ConfigError(
                f"refusing to bind {self.host} without an API key: set {API_KEY_ENV} "
                "(or endpoint.api_key), or keep host at 127.0.0.1"
            )

    def warnings(self) -> list[str]:
        """Things that are allowed but worth knowing before the server starts."""
        return [
            *_parser_warnings(self),
            *_lora_warnings(self),
            *_exposure_warnings(self),
            *_context_warnings(self),
        ]


def smallest_rank(rank: int) -> int:
    """The smallest limit vLLM accepts that still fits ``rank``."""
    for allowed in LORA_RANKS:
        if allowed >= rank:
            return allowed
    raise ConfigError(f"LoRA rank {rank} exceeds the largest vLLM can serve ({LORA_RANKS[-1]})")


def base_mismatch(name: str, trained_on: str, served: str) -> str:
    return (
        f"adapter {name} was trained on '{trained_on}' but the server's base model is "
        f"'{served}'. It would load and answer badly. If they are the same weights in another "
        "format, set allow_base_mismatch (--allow-base-mismatch)"
    )


def load_plan(recipe: Path | None, overrides: Mapping[str, Any], *, model: str) -> ServePlan:
    """Build a plan from a YAML recipe, with ``overrides`` winning field by field.

    ``model`` is used when neither names one. Adapters given on the command line
    are added to those in the recipe.
    """
    values: dict[str, Any] = {"model": model}
    if recipe is not None:
        values.update(_read_recipe(recipe))
    for key, value in overrides.items():
        if value is None:
            continue
        if key == "lora_modules":
            values[key] = {**(values.get(key) or {}), **value}
        else:
            values[key] = value
    try:
        return ServePlan.model_validate(values)
    except ValidationError as exc:
        problems = "; ".join(
            ": ".join(filter(None, [".".join(map(str, e["loc"])), e["msg"]]))
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise ConfigError(f"invalid serve plan: {problems}") from None


def _read_recipe(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read recipe {path}: {exc.strerror}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: not valid YAML") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping of serve options")
    # An empty value means "use the default", as it does in settings.yaml.
    return {str(key): value for key, value in raw.items() if value is not None}


def _managed_flag(arg: str) -> str | None:
    """The managed option ``arg`` would set.

    vLLM accepts underscores for dashes and argparse accepts any unambiguous
    prefix, so ``--ho=0.0.0.0`` has to be recognised as ``--host``.
    """
    if not arg.startswith("--"):
        return next((short for short in _MANAGED_SHORT_FLAGS if arg.startswith(short)), None)
    flag = arg.split("=", maxsplit=1)[0].replace("_", "-")
    flag = re.sub(r"^--(no-enable|no-disable|disable)-", "--enable-", flag)
    return next((managed for managed in _MANAGED_FLAGS if managed.startswith(flag)), None)


def _parser_warnings(plan: ServePlan) -> list[str]:
    notes = []
    if plan.tool_call_parser and plan.tool_call_parser not in TOOL_PARSERS:
        notes.append(f"tool_call_parser '{plan.tool_call_parser}' is not one vLLM 0.35 ships")
    if plan.reasoning_parser and plan.reasoning_parser not in REASONING_PARSERS:
        notes.append(f"reasoning_parser '{plan.reasoning_parser}' is not one vLLM 0.35 ships")
    if "qwen3" in plan.model.lower() and not plan.reasoning_parser:
        notes.append(
            "Qwen3 models write their reasoning into the answer unless reasoning_parser is set "
            "(for example 'qwen3')"
        )
    if plan.tool_call_parser:
        notes.append(
            "tool calling is on: clients must send 'tools' in the request, and the parser must "
            "match the format this model writes. Verify with 'artifish serve check --tools', "
            "which streams; a non-streaming test can pass while streaming is broken"
        )
    return notes


def _lora_warnings(plan: ServePlan) -> list[str]:
    notes = []
    if plan.runtime_lora:
        notes.append(
            f"{RUNTIME_LORA_ENV} lets every client that can reach the server load and unload "
            "adapters. vLLM does not intend it for exposed servers: keep it on loopback, or "
            "behind the API key on a trusted network"
        )
        if not plan.lora_modules and plan.max_lora_rank is None:
            notes.append(
                f"adapters above rank {plan.lora_rank} will be refused at runtime; "
                "set max_lora_rank to the largest rank you train"
            )
    for name, info in plan.adapters.items():
        if info.base_model is None:
            notes.append(f"adapter {name} does not record its base model; check it is {plan.model}")
        elif not same_base_model(info.base_model, plan.model):
            notes.append(f"adapter {name} was trained on '{info.base_model}' (allowed)")
    return notes


def _exposure_warnings(plan: ServePlan) -> list[str]:
    notes = []
    if any(arg.replace("_", "-") == "--trust-remote-code" for arg in plan.extra_args):
        notes.append("--trust-remote-code runs Python code from the model repository; pin it")
    if not plan.is_private:
        notes.append(
            "the API key only protects paths under /v1 and a few others; /metrics, /tokenize and "
            "/health stay open. Put a TLS proxy that forwards only /v1 in front"
        )
    return notes


def _context_warnings(plan: ServePlan) -> list[str]:
    config = kv.find_model_config(plan.model)
    limit = kv.context_limit(config) if config else None
    length = plan.max_model_len or limit
    notes = []
    if plan.max_model_len and limit and plan.max_model_len > limit:
        notes.append(
            f"max_model_len {plan.max_model_len} exceeds the {limit} positions in config.json; "
            "vLLM refuses this unless the model scales its position encoding"
        )
    if length is None or length < _LARGE_CONTEXT:
        return notes
    estimate = (
        kv.estimate(config, plan.max_model_len, full_precision=plan.full_precision)
        if config
        else None
    )
    cost = (
        f" (roughly {estimate.gib_per_request:.1f} GiB for one full-length request)"
        if estimate and estimate.unsupported is None
        else ""
    )
    notes.append(
        f"the server will advertise a {length}-token context, but KV cache memory decides how "
        f"much of it is usable{cost}. Set max_model_len to what your prompts need"
    )
    return notes
