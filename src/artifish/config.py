"""Typed settings.

Resolution order, later wins: defaults, ``settings.yaml``, environment
variables. Environment names are ``ARTIFISH_<SECTION>__<FIELD>``, for example
``ARTIFISH_ENDPOINT__BASE_URL``. The flat upper-case keys used by ArtiFish 0.1
are still accepted and mapped onto the sections below.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from artifish.errors import ConfigError

DEFAULT_SETTINGS_FILE = "settings.yaml"
ENV_PREFIX = "ARTIFISH_"

# ArtiFish 0.1 key -> (section, field)
LEGACY_KEYS: dict[str, tuple[str, str]] = {
    "HUGGINGFACE_TOKEN": ("hub", "token"),
    "MODEL_ID": ("model", "id"),
    "DOWNLOAD_DIR": ("model", "path"),
    "DATA_DIR": ("rag", "data_dir"),
    "CHROMA_DB_PATH": ("rag", "chroma_path"),
    "DB_LOGS_DIR": ("rag", "state_dir"),
    "CASSANDRA_CONTACT_POINTS": ("cassandra", "hosts"),
    "CASSANDRA_KEYSPACE": ("cassandra", "keyspace"),
    "SERPAPI_KEY": ("web", "serpapi_key"),
}


class _Section(BaseModel):
    # Unknown keys are errors: a typo that silently falls back to a default is
    # far more expensive to find than one that is reported at start-up.
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @field_validator("*", mode="before")
    @classmethod
    def _empty_means_unset(cls, value: Any, info: ValidationInfo) -> Any:
        # Compose files pass on unset variables as empty text. Taken literally
        # that is a model without a name, or "." as the document directory.
        name = str(info.field_name)
        if not _is_blank(value) or name in _MAY_BE_BLANK:
            return value
        if _allows_none(cls.model_fields[name].annotation):
            return None
        raise ValueError("must not be empty; remove it to use the default")


# Some models accept no system prompt.
_MAY_BE_BLANK = {"system_prompt"}


def _is_blank(value: Any) -> bool:
    return isinstance(value, str) and not value.strip()


def _allows_none(annotation: Any) -> bool:
    return type(None) in get_args(annotation)


class HubSettings(_Section):
    token: SecretStr | None = None


class ModelSettings(_Section):
    id: str = "Qwen/Qwen3-1.7B"
    path: Path | None = Field(default=None, description="Local copy; preferred over id when set.")
    load_in_4bit: bool = False
    max_context_tokens: int = Field(default=8192, ge=512)
    # Reasoning models truncate mid-answer at small budgets, which reads as a
    # quality regression, so the default leaves room for the trace.
    max_new_tokens: int = Field(default=2048, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)


class EndpointSettings(_Section):
    """An OpenAI-compatible server such as vLLM."""

    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: SecretStr | None = None
    model: str | None = Field(default=None, description="Served model or adapter name.")
    timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=3, ge=0)

    @field_validator("base_url")
    @classmethod
    def _http_only(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")


class JudgeSettings(EndpointSettings):
    """The model that grades answers. Keep it different from the one under test."""


class RagSettings(_Section):
    data_dir: Path | None = None
    store: Literal["chroma", "cassandra", "memory"] = "chroma"
    state_dir: Path = Path("artifish_state")
    chroma_path: Path = Path("artifish_state/chroma")
    collection: str = Field(default="artifish_documents", pattern=r"^[A-Za-z][A-Za-z0-9_]{2,47}$")
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str | None = "BAAI/bge-reranker-base"
    chunk_chars: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=200, ge=0)
    candidate_k: int = Field(default=20, ge=1)
    # Three passages miss too often; ten dilute attention and cost tokens.
    top_k: int = Field(default=5, ge=1)
    min_similarity: float = Field(default=0.3, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=8000, ge=500)


class CassandraSettings(_Section):
    hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1"], min_length=1)
    port: int = Field(default=9042, ge=1, le=65535)
    keyspace: str = Field(default="artifish", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,47}$")
    username: str | None = None
    password: SecretStr | None = None
    ssl: bool = False
    ca_cert: Path | None = None
    replication: dict[str, str | int] = {"class": "SimpleStrategy", "replication_factor": 1}

    @field_validator("hosts", mode="before")
    @classmethod
    def _split_hosts(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [h.strip() for h in value.split(",") if h.strip()]
        return value


class WebSettings(_Section):
    provider: Literal["none", "serpapi", "searxng"] = "none"
    serpapi_key: SecretStr | None = None
    searxng_url: str | None = None
    max_results: int = Field(default=4, ge=1, le=20)
    timeout_s: float = Field(default=15.0, gt=0)


class ChatSettings(_Section):
    host: str = "127.0.0.1"
    port: int = Field(default=7860, ge=1, le=65535)
    username: str | None = None
    password: SecretStr | None = None
    system_prompt: str = "You are a careful cybersecurity assistant. Say so when you are unsure."
    feedback_dir: Path = Path("artifish_state/feedback")

    @field_validator("host")
    @classmethod
    def _without_brackets(cls, value: str) -> str:
        # The brackets around an IPv6 address belong to URLs, not to sockets.
        return value.strip("[]")


class Settings(_Section):
    hub: HubSettings = Field(default_factory=HubSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    endpoint: EndpointSettings = Field(default_factory=EndpointSettings)
    judge: JudgeSettings | None = None
    rag: RagSettings = Field(default_factory=RagSettings)
    cassandra: CassandraSettings = Field(default_factory=CassandraSettings)
    web: WebSettings = Field(default_factory=WebSettings)
    chat: ChatSettings = Field(default_factory=ChatSettings)

    @field_validator("judge", mode="before")
    @classmethod
    def _judge_needs_a_value(cls, value: Any) -> Any:
        # The section itself switches the judge on, which empty settings must not do.
        if (
            isinstance(value, dict)
            and value.keys() <= JudgeSettings.model_fields.keys()  # else report the typo
            and all(item is None or _is_blank(item) for item in value.values())
        ):
            return None
        return value


def is_loopback(host: str) -> bool:
    """Whether binding ``host`` keeps a service private to this machine."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def load_settings(
    path: Path | str | None = None, *, env: Mapping[str, str] | None = None
) -> Settings:
    """Build :class:`Settings` from a file and the environment.

    An explicit ``path`` must exist; the default ``settings.yaml`` is optional.
    """
    env = os.environ if env is None else env
    explicit = path or env.get(f"{ENV_PREFIX}CONFIG")
    file = Path(explicit) if explicit else Path(DEFAULT_SETTINGS_FILE)
    raw: dict[str, Any] = {}
    if file.is_file():
        raw = _read_yaml(file)
    elif explicit:
        raise ConfigError(f"settings file not found: {file}")

    merged = _fold_legacy(raw, file)
    _apply_env(merged, env)
    token = env.get("HF_TOKEN")
    if token and not (merged.get("hub") or {}).get("token"):
        merged.setdefault("hub", {})["token"] = token
    try:
        return Settings.model_validate(merged)
    except ValidationError as exc:
        # ``include_input=False``: a mistyped secret must not be echoed back.
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise ConfigError(f"invalid settings: {problems}") from None


def _read_yaml(file: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f":{mark.line + 1}" if mark else ""
        raise ConfigError(f"{file}{where}: not valid YAML") from None
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{file}: expected a mapping at the top level")
    return raw


def _fold_legacy(raw: dict[str, Any], file: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    legacy: dict[str, Any] = {}
    for key, value in raw.items():
        if key in LEGACY_KEYS:
            legacy[key] = value
        elif value is None:
            continue  # an empty section means "use the defaults"
        elif isinstance(value, dict):
            out[key] = dict(value)
        else:
            raise ConfigError(f"{file}: '{key}' is not a known setting or section")
    for key, value in legacy.items():
        section, field = LEGACY_KEYS[key]
        # Placeholder values such as "xxxx" were shipped in the 0.1 example file.
        if value in (None, "") or (isinstance(value, str) and set(value) == {"x"}):
            continue
        out.setdefault(section, {}).setdefault(field, value)
    if "SERPAPI_KEY" in legacy and out.get("web", {}).get("serpapi_key"):
        out["web"].setdefault("provider", "serpapi")
    return out


# Kubernetes describes a service named "artifish-chat" to every container in such
# variables, for example ARTIFISH_CHAT_PORT=tcp://10.0.0.1:7860.
_SERVICE_NAME = re.compile(r"_SERVICE_(HOST|PORT)(_\w+)?$|_PORT_\d+_(TCP|UDP|SCTP)")
_SERVICE_VALUE = re.compile(r"(tcp|udp|sctp)://")


def _apply_env(merged: dict[str, Any], env: Mapping[str, str]) -> None:
    for name, value in env.items():
        if not name.startswith(ENV_PREFIX):
            continue
        if "__" not in name:
            _check_flat_name(name, value)
            continue
        section, _, field = name[len(ENV_PREFIX) :].lower().partition("__")
        if section not in Settings.model_fields:
            raise ConfigError(f"{name}: unknown settings section '{section}'")
        merged.setdefault(section, {})[field] = _env_value(name, value, _annotation(section, field))


def _check_flat_name(name: str, value: str) -> None:
    """Report a single underscore between section and field, the likeliest typo."""
    if _SERVICE_NAME.search(name) or _SERVICE_VALUE.match(value):
        return
    for section in Settings.model_fields:
        start = f"{ENV_PREFIX}{section.upper()}"
        if name.startswith(f"{start}_"):
            meant = f"{start}__{name[len(start) + 1 :]}"
            raise ConfigError(
                f"{name}: section and setting are separated by two underscores: {meant}"
            )


def _annotation(section: str, field: str) -> Any:
    """The type of a setting, or None if there is no such setting."""
    declared = Settings.model_fields[section].annotation
    for model in (declared, *get_args(declared)):
        if isinstance(model, type) and issubclass(model, BaseModel):
            info = model.model_fields.get(field)
            return info.annotation if info else None
    return None


def _env_value(name: str, value: str, annotation: Any) -> Any:
    if value == "null" and _allows_none(annotation):
        return None
    # Only where a list or mapping is expected: a password may start with "[".
    if get_origin(annotation) in (list, dict) and value.startswith(("[", "{")):
        try:
            return yaml.safe_load(value)
        except yaml.YAMLError:
            raise ConfigError(f"{name}: not a valid list or mapping") from None
    return value
