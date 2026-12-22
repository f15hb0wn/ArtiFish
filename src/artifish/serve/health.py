"""Liveness, readiness and tool-calling checks for a model server.

They answer different questions. Liveness says the process should not be
restarted. Readiness says traffic can be sent: the expected models are listed
*and* one real completion works, because a server can report healthy while the
model behind it cannot generate.
"""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from artifish.config import EndpointSettings
from artifish.errors import EndpointError
from artifish.llm import ChatClient
from artifish.redact import redact
from artifish.serve.endpoint import (
    http_client,
    model_cards,
    request,
    status_error,
    transport_error,
)

_PROBE_TOOL = "lookup_host"
_PROBE_ARGUMENT = "hostname"

# Tool-call markup from common model families. Seeing it in the answer text
# means the model called the tool and the parser did not recognise the format.
_RAW_MARKUP = (
    "<tool_call",
    "<function=",
    "[TOOL_CALLS]",
    "<|python_tag|>",
    "<|tool_call",
    '"name": "lookup_host"',
)


@dataclass(frozen=True, slots=True)
class Check:
    """The outcome of one probe."""

    name: str
    ok: bool
    detail: str
    elapsed_s: float = 0.0
    status: int | None = None


@dataclass(slots=True)
class ToolCall:
    """A tool call assembled from stream deltas."""

    name: str = ""
    arguments: str = ""


@dataclass(slots=True)
class ToolStream:
    """What a streamed answer amounted to once every delta was applied."""

    calls: dict[int, ToolCall] = field(default_factory=dict)
    text: str = ""
    finish_reason: str | None = None


def check_port_free(settings: EndpointSettings) -> Check:
    """Nothing accepts connections at the endpoint's address yet.

    Run before a server starts. vLLM notices a taken port only after a slow
    import, and until then the other server would pass the readiness checks.
    """
    url = httpx.URL(settings.base_url)
    port = url.port or (443 if url.scheme == "https" else 80)

    def probe() -> str:
        try:
            socket.create_connection((url.host, port), timeout=min(5.0, settings.timeout_s)).close()
        except OSError:
            return f"nothing accepts connections on {url.host}:{port}"
        raise EndpointError(
            f"something already accepts connections on {url.host}:{port}; stop it or choose "
            "another port"
        )

    return _timed("port", probe)


def check_live(settings: EndpointSettings) -> Check:
    """The engine process is alive. Says nothing about whether it can answer."""

    def probe() -> str:
        request(settings, "GET", "/health")
        return "/health answered"

    return _timed("live", probe)


def check_models(settings: EndpointSettings, expected: Sequence[str]) -> Check:
    """Every expected model or adapter is listed by the server."""

    def probe() -> str:
        served = [str(card["id"]) for card in model_cards(settings)]
        missing = [name for name in expected if name not in served]
        if missing:
            raise EndpointError(
                f"not served: {', '.join(missing)} (serving {', '.join(served) or 'nothing'})"
            )
        if not served:
            raise EndpointError("the server lists no models")
        return f"serving {', '.join(served)}"

    return _timed("models", probe)


def check_completion(settings: EndpointSettings, model: str) -> Check:
    """One tiny real completion. Reasoning counts: it is still generated text."""

    def probe() -> str:
        once = settings.model_copy(update={"max_retries": 0})
        with ChatClient(once) as client:
            result = client.chat(
                [{"role": "user", "content": "Reply with the word ready."}],
                model=model,
                max_tokens=16,
                temperature=0,
            )
        if not (result.content or result.reasoning or result.completion_tokens):
            raise EndpointError("the completion was empty")
        return f"{model} generated {result.completion_tokens or 'some'} tokens"

    return _timed(f"completion:{model}", probe)


def check_tools(settings: EndpointSettings, model: str) -> Check:
    """A streamed tool call arrives with a name and valid JSON arguments.

    Streaming on purpose: servers parse streamed and complete answers with
    different code, and the complete one can be fine while the streamed one
    drops the name. ``tool_choice`` is "auto" because forcing a call constrains
    the output and would bypass the parser being tested.
    """

    def probe() -> str:
        result = _stream_tool_call(settings, model)
        _validate_tool_stream(result)
        return f"streamed call to {_PROBE_TOOL} parsed"

    return _timed("tools", probe)


def readiness(
    settings: EndpointSettings, expected: Sequence[str] = (), *, tools: bool = False
) -> list[Check]:
    """Run the checks in order; later ones are pointless once an earlier one fails."""
    checks = [check_live(settings)]
    if checks[-1].ok:
        checks.append(check_models(settings, expected))
    if not checks[-1].ok:
        return checks
    models = list(expected)
    if not models:
        try:
            with ChatClient(settings) as client:
                models = [client.model]
        except EndpointError as exc:
            return [*checks, Check("completion", False, str(exc))]
    checks += [check_completion(settings, model) for model in models]
    if tools and checks[-1].ok:
        checks += [check_tools(settings, models[-1])]
    return checks


def wait_until_ready(
    probe: Callable[[], list[Check]],
    wait_s: float,
    *,
    poll_s: float = 2.0,
    on_wait: Callable[[Check], None] = lambda _: None,
    alive: Callable[[], bool] = lambda: True,
) -> list[Check]:
    """Repeat ``probe`` until every check passes or ``wait_s`` runs out.

    A rejected key does not get better with time, so that ends the wait. So does
    the end of the server process, even if the checks pass: then another server
    is answering on its port. A process that has yet to notice the taken port is
    still alive, so rule that out with ``check_port_free`` before starting it.
    """
    deadline = time.monotonic() + wait_s
    while True:
        checks = probe()
        if not alive():
            detail = "the server process has exited; its log says why"
            return [*checks, Check("process", False, detail)]
        failed = next((check for check in checks if not check.ok), None)
        if failed is None or failed.status in (401, 403):
            return checks
        if time.monotonic() + poll_s >= deadline:
            return checks
        on_wait(failed)
        time.sleep(poll_s)


def process_alive(pid: int) -> bool:
    """Whether the process is running. POSIX only: on Windows ``os.kill`` would end it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # It exists and belongs to someone else.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True  # No /proc here, or it hides other users' processes.
    # An exited process keeps its id until its parent collects it. The state
    # follows the name, which is in parentheses and may contain some itself.
    return stat.rpartition(")")[2].split()[0] not in ("Z", "X")


def assemble_tool_stream(events: Iterable[dict[str, Any]]) -> ToolStream:
    """Fold streamed deltas into finished calls.

    The name arrives once and the arguments in fragments, keyed by ``index``.
    """
    result = ToolStream()
    for event in events:
        for choice in event.get("choices") or ():
            delta = choice.get("delta") or {}
            result.finish_reason = choice.get("finish_reason") or result.finish_reason
            result.text += delta.get("content") or ""
            for part in delta.get("tool_calls") or ():
                call = result.calls.setdefault(part.get("index") or 0, ToolCall())
                function = part.get("function") or {}
                call.name += function.get("name") or ""
                call.arguments += function.get("arguments") or ""
    return result


def _validate_tool_stream(result: ToolStream) -> None:
    if result.finish_reason == "abort":
        raise EndpointError(
            "the server aborted the request before the answer was finished. It may be shutting "
            "down; check its log and try again"
        )
    if not result.calls:
        if any(mark in result.text for mark in _RAW_MARKUP):
            raise EndpointError(
                "the model wrote a tool call but it arrived as plain text: the server's "
                "--tool-call-parser does not match this model's format"
            )
        if result.finish_reason == "length":
            raise EndpointError("the answer hit the token limit before any tool call")
        raise EndpointError(
            "no tool call was made. The model may not support tools, or its chat template "
            "does not present them"
        )
    call = result.calls[min(result.calls)]
    if not call.name:
        raise EndpointError(
            "the streamed tool call has no name: the --tool-call-parser swallowed the call "
            "without understanding it, so it does not match this model's format"
        )
    if call.name != _PROBE_TOOL:
        raise EndpointError(f"the model called '{call.name[:80]}', which was not offered")
    try:
        arguments = json.loads(call.arguments)
    except ValueError as exc:
        raise EndpointError("the streamed tool arguments are not valid JSON") from exc
    if not isinstance(arguments, dict) or _PROBE_ARGUMENT not in arguments:
        raise EndpointError(f"the tool arguments lack the required '{_PROBE_ARGUMENT}'")


def _stream_tool_call(settings: EndpointSettings, model: str) -> ToolStream:
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": f"Use the {_PROBE_TOOL} tool to look up mail.example.com."}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": _PROBE_TOOL,
                    "description": "Look up what is known about a host.",
                    "parameters": {
                        "type": "object",
                        "properties": {_PROBE_ARGUMENT: {"type": "string"}},
                        "required": [_PROBE_ARGUMENT],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "stream": True,
        "temperature": 0,
        # Room for a reasoning model to think before it calls.
        "max_tokens": 1024,
    }
    try:
        with (
            http_client(settings) as http,
            http.stream("POST", f"{settings.base_url}/chat/completions", json=body) as response,
        ):
            if response.status_code >= 400:
                response.read()
                raise status_error("/chat/completions", response)
            return assemble_tool_stream(_events(response))
    except httpx.HTTPError as exc:
        raise transport_error(settings, exc) from exc


def _events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError as exc:
            raise EndpointError("the server sent a malformed stream event") from exc
        if isinstance(event, dict) and (error := event.get("error")):
            raise EndpointError(f"the server failed mid-stream: {redact(str(error))[:300]}")
        yield event
    raise EndpointError("the stream ended before the server finished the answer")


def _timed(name: str, probe: Callable[[], str]) -> Check:
    started = time.perf_counter()
    try:
        detail, ok, status = probe(), True, None
    except EndpointError as exc:
        detail, ok, status = str(exc), False, exc.status
    return Check(name, ok, detail, time.perf_counter() - started, status)
