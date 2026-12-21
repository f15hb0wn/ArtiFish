"""``artifish doctor``: what works on this machine, and what to do about the rest.

Only problems that stop ArtiFish itself count as failures. A missing GPU or an
unreachable server is normal on a laptop, so those are warnings.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from importlib import metadata, util
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import BaseModel

from artifish import __version__
from artifish.cliutil import settings_from
from artifish.config import (
    DEFAULT_SETTINGS_FILE,
    ENV_PREFIX,
    EndpointSettings,
    Settings,
    load_settings,
)
from artifish.errors import ArtifishError, ConfigError
from artifish.redact import redact
from artifish.serve.endpoint import endpoint_settings, is_private, model_cards
from artifish.serve.kv import hf_cache_dir

app = typer.Typer()

_LOW_DISK_GIB = 20
_ENDPOINT_TIMEOUT_S = 3.0

Status = Literal["ok", "info", "warn", "fail"]


@dataclass(frozen=True, slots=True)
class Finding:
    name: str
    status: Status
    detail: str


@app.callback(invoke_without_command=True)
def doctor(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Check this machine and your settings. Exits non-zero only on failures."""
    findings = diagnose(ctx)
    failed = any(finding.status == "fail" for finding in findings)
    if as_json:
        report = {"ok": not failed, "findings": [asdict(finding) for finding in findings]}
        typer.echo(json.dumps(report, indent=2))
    else:
        width = max(len(finding.name) for finding in findings)
        for finding in findings:
            typer.echo(f"{finding.status:4}  {finding.name:{width}}  {finding.detail}")
    if failed:
        raise typer.Exit(1)


def diagnose(ctx: typer.Context) -> list[Finding]:
    """Run every check. One that fails never hides the others."""
    findings = [check_python(), *check_packages(), check_gpu(), check_torch(), check_vllm()]
    file = settings_file(ctx)
    try:
        settings = settings_from(ctx)
    except ConfigError as exc:
        findings.append(Finding("settings", "fail", redact(str(exc))))
    else:
        source = str(file) if file.is_file() else "defaults and environment (no settings file)"
        findings.append(Finding("settings", "ok", source))
        findings += check_secrets(settings)
        findings += check_disk(settings)
        findings += check_endpoint("endpoint", endpoint_settings(settings.endpoint))
        if settings.judge is not None:
            findings += check_endpoint("judge", settings.judge)
    findings += check_permissions(file)
    return findings


def check_python() -> Finding:
    version = platform.python_version()
    detail = f"{version} on {platform.system()} {platform.machine()}"
    if sys.version_info < (3, 11):  # noqa: UP036 - a source checkout skips pip's check
        return Finding("python", "fail", f"{detail}; ArtiFish needs 3.11 or newer")
    return Finding("python", "ok", detail)


def check_packages() -> list[Finding]:
    """Versions of the core packages, and which extras are complete."""
    try:
        requirements = metadata.requires("artifish") or []
    except metadata.PackageNotFoundError:
        return [Finding("artifish", "warn", f"{__version__} (not installed; running from source)")]
    findings = [Finding("artifish", "ok", __version__)]
    extras: dict[str, list[str]] = {}
    for requirement in requirements:
        name = re.split(r"[\s\[<>=!~;(]", requirement, maxsplit=1)[0]
        extra = re.search(r"extra\s*==\s*['\"]([\w-]+)['\"]", requirement)
        if extra is None:
            version = _version(name)
            findings.append(
                Finding(name, "ok" if version else "fail", version or "required, not installed")
            )
        elif extra.group(1) != "all":  # only repeats the others
            extras.setdefault(extra.group(1), []).append(name)
    for extra_name, names in extras.items():
        findings.append(_extra_finding(extra_name, names))
    return findings


def check_gpu() -> Finding:
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return Finding("gpu", "warn", "nvidia-smi not found; training and serving need a GPU")
    query = "name,memory.total,memory.free,driver_version"
    try:
        result = subprocess.run(  # noqa: S603 - fixed arguments
            [tool, f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return Finding("gpu", "warn", f"nvidia-smi failed ({type(exc).__name__})")
    rows = [line.split(", ") for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        return Finding("gpu", "warn", "nvidia-smi lists no GPU")
    described = [
        f"{row[0]}, {row[1]} total, {row[2]} free, driver {row[3]}" if len(row) == 4 else row[0]
        for row in rows
    ]
    return Finding("gpu", "ok", "; ".join(described))


def check_torch() -> Finding:
    if util.find_spec("torch") is None:
        return Finding("torch", "info", "not installed")
    try:
        import torch
    except (ImportError, OSError) as exc:  # a build for the wrong platform or CUDA
        return Finding("torch", "warn", f"installed but cannot be imported ({exc})")
    if torch.cuda.is_available():
        return Finding("torch", "ok", f"{torch.__version__}, CUDA {torch.version.cuda} available")
    return Finding("torch", "warn", f"{torch.__version__} cannot use CUDA here")


def check_vllm() -> Finding:
    program = shutil.which("vllm")
    if program is None:
        return Finding(
            "vllm", "info", "not on PATH; 'artifish serve run' needs it (use a separate virtualenv)"
        )
    if util.find_spec("vllm") is not None:
        return Finding(
            "vllm",
            "warn",
            f"{program} shares ArtiFish's environment; it pins its own torch, so training extras "
            "may conflict. A separate virtualenv avoids that",
        )
    return Finding("vllm", "ok", program)


def check_disk(settings: Settings) -> list[Finding]:
    """Free space where models are downloaded and where ArtiFish keeps its state."""
    findings = []
    for name, path in (("model cache", hf_cache_dir()), ("state", settings.rag.state_dir)):
        # Neither directory has to exist yet; its nearest parent shares the disk.
        place = path.absolute()
        while not place.exists():
            place = place.parent
        free = shutil.disk_usage(place).free / 1024**3
        low = free < _LOW_DISK_GIB
        findings.append(
            Finding(f"disk ({name})", "warn" if low else "ok", f"{free:.0f} GiB free at {path}")
        )
    return findings


def check_secrets(settings: Settings) -> list[Finding]:
    """Which secrets are configured. Values, even partial ones, are never shown."""
    return [
        Finding(f"secret {name}", "info", "set" if value else "unset")
        for name, value in _secrets(settings)
    ]


def check_permissions(file: Path) -> list[Finding]:
    """Warn when other users can read a settings file that holds secrets."""
    if os.name != "posix" or not file.is_file():
        return []
    mode = stat.S_IMODE(file.stat().st_mode)
    if not mode & 0o044:
        return []
    try:
        from_file = load_settings(file, env={})
    except ArtifishError:
        return []  # already reported as invalid settings
    if not any(value for _, value in _secrets(from_file)):
        return []
    return [
        Finding(
            "settings file",
            "warn",
            f"{file} contains secrets and is readable by other users ({mode:o}); "
            f"run: chmod 600 {file}",
        )
    ]


def check_endpoint(name: str, configured: EndpointSettings) -> list[Finding]:
    """Reach the model server and compare what it serves with the settings."""
    url = redact(configured.base_url)
    findings = []
    if (
        configured.api_key is not None
        and configured.base_url.startswith("http://")
        and not is_private(configured)
    ):
        findings.append(
            Finding(f"{name} key", "warn", f"the API key is sent unencrypted to {url}; use https")
        )
    probe = configured.model_copy(update={"timeout_s": _ENDPOINT_TIMEOUT_S})
    try:
        cards = model_cards(probe)
    except ArtifishError as exc:
        return [*findings, Finding(name, "warn", redact(str(exc)))]
    served = [str(card["id"]) for card in cards]
    listing = f"{url} serves {', '.join(served) or 'nothing'}"
    if configured.model and configured.model not in served:
        return [*findings, Finding(name, "warn", f"{listing}; '{configured.model}' is missing")]
    return [*findings, Finding(name, "ok", listing)]


def settings_file(ctx: typer.Context) -> Path:
    """The file the root command reads, by the same rules as ``load_settings``."""
    chosen = ctx.find_root().params.get("config") or os.environ.get(f"{ENV_PREFIX}CONFIG")
    return Path(chosen or DEFAULT_SETTINGS_FILE)


def _extra_finding(extra: str, names: list[str]) -> Finding:
    versions = {name: _version(name) for name in names}
    missing = [name for name, version in versions.items() if version is None]
    if missing:
        detail = f"missing {', '.join(missing)}; pip install 'artifish[{extra}]'"
        return Finding(f"extra {extra}", "info", detail)
    installed = ", ".join(f"{name} {version}" for name, version in versions.items())
    return Finding(f"extra {extra}", "ok", installed)


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _secrets(model: BaseModel, prefix: str = "") -> Iterator[tuple[str, bool]]:
    """Yield every secret field by dotted name, so new settings are covered too."""
    for name, field in type(model).model_fields.items():
        value = getattr(model, name)
        if isinstance(value, BaseModel):
            yield from _secrets(value, f"{prefix}{name}.")
        elif "SecretStr" in str(field.annotation):
            yield f"{prefix}{name}", bool(value is not None and value.get_secret_value())
