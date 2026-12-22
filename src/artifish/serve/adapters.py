"""Promote and roll back LoRA adapters on a running server.

A promotion loads the candidate next to the adapter that is serving, proves it
can answer, and only then records it as active. The previous adapter stays
loaded, so going back is a matter of changing a name and not of loading weights
during an incident.

Clients choose an adapter by sending its name as ``model``. ``artifish adapter
active`` prints the current one; use it for ``endpoint.model`` (or
``ARTIFISH_ENDPOINT__MODEL``) when starting a client. Promotion does not
redirect clients that are already running.

Served names carry a digest of the adapter's files (``soc-3f2a9c41d07e``).
Loading new weights under an old name would leave clients, logs and vLLM's
prefix cache unable to tell the two apart.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from artifish.config import EndpointSettings
from artifish.errors import ConfigError, EndpointError, GateFailedError
from artifish.fsio import sha256_text, write_json
from artifish.redact import redact
from artifish.serve.adapter_files import adapter_digest, read_adapter, same_base_model
from artifish.serve.endpoint import is_private, model_cards, request
from artifish.serve.health import check_completion
from artifish.serve.plan import NAME_PATTERN, RUNTIME_LORA_ENV, base_mismatch

DEFAULT_STATE_FILE = Path("artifish_state/adapters.json")

_DIGEST_CHARS = 12


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GateEvidence(_Record):
    """Which gate report justified a promotion, so it can be found again."""

    path: str
    sha256: str
    promoted: bool
    baseline: str


class Deployed(_Record):
    """One adapter version as the server knows it."""

    served_name: str
    adapter: str
    path: Path
    digest: str
    base_model: str | None = None
    gate: GateEvidence | None = None


class Event(_Record):
    action: Literal["promote", "rollback"]
    at: str
    active: str
    replaced: str
    endpoint: str
    forced: bool = False
    reason: str | None = None
    gate_sha256: str | None = None


class Registry(_Record):
    """The state file. ``active`` is None while clients should use ``base_name``."""

    version: Literal[1] = 1
    base_name: str = ""
    active: Deployed | None = None
    previous: Deployed | None = None
    history: list[Event] = Field(default_factory=list)

    @property
    def active_name(self) -> str:
        return self.active.served_name if self.active else self.base_name


@dataclass(frozen=True, slots=True)
class Candidate:
    """What the operator asks to promote."""

    path: Path
    name: str
    gate_report: Path | None = None
    force: bool = False
    reason: str | None = None
    allow_base_mismatch: bool = False


def load_registry(state: Path) -> Registry:
    """Read the state file; a missing one is an empty registry."""
    try:
        text = state.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Registry()
    except OSError as exc:
        raise ConfigError(f"cannot read {state}: {exc.strerror}") from exc
    try:
        return Registry.model_validate_json(text)
    except ValidationError as exc:
        raise ConfigError(
            f"{state} is not a valid adapter registry; restore it from a backup or move it away"
        ) from exc


def active_name(state: Path) -> str:
    """The name clients should send as ``model``."""
    registry = load_registry(state)
    if not registry.active_name:
        raise ConfigError(f"no adapter has been promoted yet ({state})")
    return registry.active_name


def promote(
    settings: EndpointSettings,
    state: Path,
    candidate: Candidate,
    *,
    note: Callable[[str], None] = lambda _: None,
) -> Registry:
    """Load, verify and activate an adapter. On any failure the registry is unchanged."""
    if candidate.force and not (candidate.reason or "").strip():
        raise ConfigError("--force needs --reason: it is recorded as the justification")
    _require_safe_endpoint(settings)
    if not re.fullmatch(NAME_PATTERN, candidate.name):
        raise ConfigError("the adapter name may use letters, digits and . _ - : / @ only")
    info = read_adapter(candidate.path)
    digest = adapter_digest(info.path)
    target = Deployed(
        served_name=f"{candidate.name}-{digest[:_DIGEST_CHARS]}",
        adapter=candidate.name,
        path=info.path,
        digest=digest,
        base_model=info.base_model,
    )
    target.gate = _check_gate(candidate, target, note)

    with _locked(state):
        registry = load_registry(state)
        if registry.active and registry.active.served_name == target.served_name:
            _ensure_served(settings, target)
            _verify(settings, target.served_name)
            note(f"{target.served_name} is already active; the registry is unchanged")
            return registry
        base = _served_base(settings)
        _check_base(target, base, candidate.allow_base_mismatch, note)
        _note_stale_baseline(target, registry, note)

        loaded_here = _ensure_served(settings, target)
        try:
            _verify(settings, target.served_name)
        except EndpointError:
            if loaded_here:
                _unload_failed(settings, target.served_name, note)
            raise
        replaced = registry.active_name or str(base["id"])
        updated = Registry(
            base_name=str(base["id"]),
            active=target,
            previous=registry.active,
            history=[
                *registry.history,
                Event(
                    action="promote",
                    at=_now(),
                    active=target.served_name,
                    replaced=replaced,
                    endpoint=redact(settings.base_url),
                    forced=candidate.force,
                    reason=candidate.reason,
                    gate_sha256=target.gate.sha256 if target.gate else None,
                ),
            ],
        )
        _save(state, updated)
        return updated


def rollback(settings: EndpointSettings, state: Path, *, reason: str | None = None) -> Registry:
    """Swap active and previous. Without a previous adapter, go back to the base model.

    Rolling back twice returns to where you started, which is what you want when
    the adapter turns out not to have been the problem.
    """
    _require_safe_endpoint(settings)
    with _locked(state):
        registry = load_registry(state)
        if registry.active is None and registry.previous is None:
            raise ConfigError(f"nothing to roll back: no adapter has been promoted ({state})")
        target = registry.previous
        if target is not None:
            _ensure_served(settings, target)
        name = target.served_name if target else registry.base_name
        _verify(settings, name)
        updated = Registry(
            base_name=registry.base_name,
            active=target,
            previous=registry.active,
            history=[
                *registry.history,
                Event(
                    action="rollback",
                    at=_now(),
                    active=name,
                    replaced=registry.active_name,
                    endpoint=redact(settings.base_url),
                    reason=reason,
                    gate_sha256=target.gate.sha256 if target and target.gate else None,
                ),
            ],
        )
        _save(state, updated)
        return updated


def reload(settings: EndpointSettings, state: Path) -> list[str]:
    """Load the recorded adapters again; vLLM forgets runtime loads when it restarts."""
    _require_safe_endpoint(settings)
    with _locked(state):
        registry = load_registry(state)
        recorded = [entry for entry in (registry.active, registry.previous) if entry]
        return [entry.served_name for entry in recorded if _ensure_served(settings, entry)]


def status(settings: EndpointSettings, registry: Registry) -> dict[str, Any]:
    """The registry plus whether each name is served right now (None if unreachable)."""
    served: set[str] | None
    try:
        served = {str(card["id"]) for card in model_cards(settings)}
    except EndpointError:
        served = None

    def entry(name: str) -> dict[str, Any] | None:
        return (
            {"name": name, "served": None if served is None else name in served} if name else None
        )

    return {
        "active": entry(registry.active_name),
        "previous": entry(registry.previous.served_name if registry.previous else ""),
        "registry": registry.model_dump(mode="json"),
    }


def _check_gate(
    candidate: Candidate, target: Deployed, note: Callable[[str], None]
) -> GateEvidence | None:
    """Return the evidence, or refuse. ``force`` records a failing report instead."""
    if candidate.gate_report is None:
        if candidate.force:
            note("promoting without a gate report (forced)")
            return None
        raise GateFailedError(
            "a gate report is required: run 'artifish eval gate' and pass --gate-report, or use "
            "--force with --reason"
        )
    # Hash the same bytes that are parsed, so the record is of what was checked.
    try:
        text = candidate.gate_report.read_bytes().decode("utf-8")
        report = json.loads(text)
    except OSError as exc:
        raise ConfigError(f"cannot read {candidate.gate_report}: {exc.strerror}") from exc
    except ValueError as exc:
        raise ConfigError(f"{candidate.gate_report}: not a JSON gate report") from exc
    if not isinstance(report, dict) or not isinstance(report.get("promoted"), bool):
        raise ConfigError(f"{candidate.gate_report}: not a gate report from 'artifish eval gate'")

    problems = []
    if not report["promoted"]:
        reasons = "; ".join(map(str, report.get("reasons") or ())) or "no reasons given"
        problems.append(f"the candidate did not pass its gate: {reasons}")
    if report.get("candidate") not in (candidate.name, target.served_name):
        problems.append(
            f"the gate report is about '{report.get('candidate')}', not '{candidate.name}'"
        )
    evaluated = report.get("candidate_adapter_sha256")
    if evaluated is None:
        problems.append(
            "the gate report does not say which adapter files were scored: run 'artifish eval "
            "run' again with --adapter and a new --out directory, then 'artifish eval gate' on "
            "it, or use --force with --reason"
        )
    elif evaluated != target.digest:
        problems.append(f"the files in {target.path} are not the adapter that was evaluated")
    if problems and not candidate.force:
        raise GateFailedError("; ".join(problems))
    for problem in problems:
        note(f"forced despite: {problem}")
    return GateEvidence(
        path=str(candidate.gate_report.resolve()),
        sha256=sha256_text(text),
        promoted=report["promoted"],
        baseline=str(report.get("baseline") or ""),
    )


def _note_stale_baseline(target: Deployed, registry: Registry, note: Callable[[str], None]) -> None:
    """A win over an older model says little about the one being replaced."""
    if target.gate is None or registry.active is None:
        return
    current = registry.active
    if target.gate.baseline not in (current.served_name, current.adapter):
        note(
            f"the gate compared against '{target.gate.baseline}', but the active adapter is "
            f"'{current.served_name}'"
        )


def _check_base(
    target: Deployed, base: dict[str, Any], allow_mismatch: bool, note: Callable[[str], None]
) -> None:
    served = str(base.get("root") or base["id"])
    if target.base_model is None:
        note(f"the adapter does not record its base model; check that it is '{served}'")
    elif not same_base_model(target.base_model, served):
        # A served alias says nothing about the weights unless the server gives the root.
        if base.get("root") and not allow_mismatch:
            raise ConfigError(base_mismatch(target.adapter, target.base_model, served))
        note(f"the adapter was trained on '{target.base_model}'; the server reports '{served}'")


def _served_base(settings: EndpointSettings) -> dict[str, Any]:
    """The base model's card: the first one without a parent."""
    base = next((card for card in model_cards(settings) if not card.get("parent")), None)
    if base is None:
        raise EndpointError("the server lists no base model")
    return base


def _ensure_served(settings: EndpointSettings, target: Deployed) -> bool:
    """Load the adapter unless it is already served; returns whether it was loaded."""
    if any(card["id"] == target.served_name for card in model_cards(settings)):
        return False
    read_adapter(target.path)
    if adapter_digest(target.path) != target.digest:
        raise ConfigError(
            f"the files in {target.path} changed since {target.served_name} was recorded; "
            "refusing to load different weights under that name"
        )
    body = {"lora_name": target.served_name, "lora_path": str(target.path)}
    try:
        request(settings, "POST", "/v1/load_lora_adapter", body=body)
    except EndpointError as exc:
        hint = (
            f". If the route is unknown, start the server with runtime_lora: true "
            f"({RUNTIME_LORA_ENV}=True); if the path is, it must exist where the server runs"
            if exc.status == 404
            else ""
        )
        raise EndpointError(
            f"could not load {target.served_name}: {exc}{hint}", status=exc.status
        ) from exc
    return True


def _verify(settings: EndpointSettings, name: str) -> None:
    check = check_completion(settings, name)
    if not check.ok:
        raise EndpointError(
            f"{name} failed its verification completion, so nothing was switched: {check.detail}",
            status=check.status,
        )


def _unload_failed(settings: EndpointSettings, name: str, note: Callable[[str], None]) -> None:
    """Best effort: the verification failure is the error that must reach the user."""
    try:
        request(settings, "POST", "/v1/unload_lora_adapter", body={"lora_name": name})
    except EndpointError as exc:
        note(f"could not unload {name}: {exc}")
    else:
        note(f"unloaded {name}")


def _require_safe_endpoint(settings: EndpointSettings) -> None:
    """Adapter routes accept a server-side path from anyone who can reach them."""
    if not is_private(settings) and settings.api_key is None:
        raise ConfigError(
            f"refusing to manage adapters on {redact(settings.base_url)} without an API key: "
            "runtime loading is only safe on loopback or on an authenticated endpoint. Set "
            "endpoint.api_key or VLLM_API_KEY"
        )


def _save(state: Path, registry: Registry) -> None:
    write_json(state, registry.model_dump(mode="json"))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def _locked(state: Path) -> Iterator[None]:
    """Hold an exclusive lock for a whole operation, loads included.

    The lock is on a sibling file because the state file itself is replaced on
    every write. The operating system releases it if the process dies.
    """
    lock = state.with_name(f"{state.name}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+", encoding="utf-8") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ConfigError(f"another adapter operation is using {state}; try again") from exc
        # Closing the file releases the lock.
        yield
