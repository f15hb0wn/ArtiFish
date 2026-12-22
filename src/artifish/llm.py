"""A small client for OpenAI-compatible chat endpoints.

Evaluation, benchmarking, deployment checks and the chat UI all talk to models
through this one class, so retries, error reporting and reasoning-trace
handling behave the same everywhere.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from artifish.config import EndpointSettings
from artifish.errors import EndpointError
from artifish.reasoning import ReasoningFilter, split_reasoning
from artifish.redact import redact

Message = Mapping[str, Any]

_RETRYABLE = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_MAX_ERROR_CHARS = 400

# vLLM answers HTTP 200 with whatever text it had when it drops a request, for
# example because it is shutting down. That fragment is not the model's answer.
_GAVE_UP = frozenset({"abort", "error"})


@dataclass(frozen=True, slots=True)
class ChatResult:
    """One finished completion. ``content`` never contains the reasoning trace."""

    content: str
    reasoning: str = ""
    finish_reason: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


@dataclass(slots=True)
class ChatStream:
    """Iterate for answer text; read the totals once iteration has finished."""

    _events: Iterator[str]
    reasoning: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_s: float | None = None  # first token of any kind, reasoning included
    latency_s: float = 0.0
    chunks: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[str]:
        return self._events


class ChatClient:
    """Synchronous client. Use as a context manager, or call :meth:`close`."""

    def __init__(
        self,
        settings: EndpointSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        backoff_s: float = 0.5,
    ) -> None:
        self.settings = settings
        self._backoff_s = backoff_s
        self._model = settings.model
        headers = {"User-Agent": "artifish"}
        if settings.api_key is not None:
            headers["Authorization"] = f"Bearer {settings.api_key.get_secret_value()}"
        self._http = httpx.Client(
            base_url=settings.base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.timeout_s, connect=min(10.0, settings.timeout_s)),
            transport=transport,
        )

    def __enter__(self) -> ChatClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    @property
    def model(self) -> str:
        """The configured model name, or the server's only model if unset."""
        if self._model is None:
            names = self.models()
            if len(names) != 1:
                raise EndpointError(
                    f"{redact(self.settings.base_url)} serves {len(names)} models "
                    f"({', '.join(names) or 'none'}); set endpoint.model to choose one"
                )
            self._model = names[0]
        return self._model

    def models(self) -> list[str]:
        """Names the server will accept, adapters included."""
        payload = self._request("GET", "/models").json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise EndpointError(
                f"{redact(self.settings.base_url)}/models returned an unexpected body"
            )
        return [str(m["id"]) for m in data if isinstance(m, dict) and "id" in m]

    def chat(self, messages: Sequence[Message], **options: Any) -> ChatResult:
        """Run one completion. ``options`` pass through (``max_tokens``, ``model``...)."""
        body = {"model": options.pop("model", None) or self.model, "messages": list(messages)}
        body.update(options)
        started = time.perf_counter()
        response = self._request("POST", "/chat/completions", json_body=body)
        latency = time.perf_counter() - started
        try:
            payload = response.json()
            choice = payload["choices"][0]
            message = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise EndpointError("the server returned a malformed completion") from exc
        _refuse_fragment(choice.get("finish_reason"))
        inline, content = split_reasoning(message.get("content") or "")
        usage = payload.get("usage") or {}
        return ChatResult(
            content=content,
            reasoning=_reasoning_field(message) or inline,
            finish_reason=choice.get("finish_reason"),
            tool_calls=tuple(message.get("tool_calls") or ()),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_s=latency,
        )

    def stream(
        self, messages: Sequence[Message], *, primed_reasoning: bool = False, **options: Any
    ) -> ChatStream:
        """Stream a completion. A stream is never retried once text has been sent."""
        body: dict[str, Any] = {
            "model": options.pop("model", None) or self.model,
            "messages": list(messages),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        body.update(options)
        result = ChatStream(iter(()))
        result._events = self._stream_events(body, result, primed_reasoning)
        return result

    def _stream_events(
        self, body: dict[str, Any], result: ChatStream, primed: bool
    ) -> Iterator[str]:
        started = time.perf_counter()
        splitter = ReasoningFilter(primed=primed)
        native: list[str] = []
        completed = False
        try:
            with self._http.stream("POST", self._path("/chat/completions"), json=body) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._error(response)
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        completed = True
                        break
                    event = _parse_event(data)
                    usage = event.get("usage") or {}
                    result.prompt_tokens = usage.get("prompt_tokens", result.prompt_tokens)
                    result.completion_tokens = usage.get(
                        "completion_tokens", result.completion_tokens
                    )
                    # The final usage event legitimately has no choices.
                    for choice in event.get("choices") or ():
                        delta = choice.get("delta") or {}
                        result.finish_reason = choice.get("finish_reason") or result.finish_reason
                        thought = _reasoning_field(delta)
                        text = delta.get("content") or ""
                        if (thought or text) and result.ttft_s is None:
                            result.ttft_s = time.perf_counter() - started
                        if thought or text:
                            result.chunks += 1
                        native.append(thought)
                        if visible := splitter.feed(text):
                            yield visible
            if not completed and result.finish_reason is None:
                raise EndpointError("the stream ended before the server finished the answer")
            if tail := splitter.flush():
                yield tail
            _refuse_fragment(result.finish_reason)
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc
        finally:
            result.latency_s = time.perf_counter() - started
            result.reasoning = "".join(native) or splitter.reasoning

    def _request(
        self, method: str, path: str, *, json_body: dict[str, Any] | None = None
    ) -> httpx.Response:
        attempts = self.settings.max_retries + 1
        for attempt in range(attempts):
            last = attempt == attempts - 1
            retry_after: float | None = None
            try:
                response = self._http.request(method, self._path(path), json=json_body)
            except httpx.RequestError as exc:
                if last or not isinstance(exc, httpx.TransportError):
                    raise self._transport_error(exc) from exc
            else:
                if response.status_code < 400:
                    return response
                if last or response.status_code not in _RETRYABLE:
                    raise self._error(response)
                retry_after = _retry_after(response)
            delay = self._backoff_s * (2**attempt) * (1 + random.random() / 4)  # noqa: S311
            time.sleep(min(30.0, max(delay, retry_after or 0.0)))
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _path(path: str) -> str:
        # Relative, so httpx keeps the "/v1" that is part of base_url.
        return path.lstrip("/")

    def _error(self, response: httpx.Response) -> EndpointError:
        """Relay the server's own explanation instead of a bare status code."""
        try:
            payload = response.json()
            detail = payload.get("error", payload) if isinstance(payload, dict) else payload
            text = detail.get("message") if isinstance(detail, dict) else str(detail)
            text = text or json.dumps(detail)
        except ValueError:
            text = response.text
        return EndpointError(
            f"{redact(self.settings.base_url)} returned HTTP {response.status_code}: "
            f"{redact(text)[:_MAX_ERROR_CHARS]}",
            status=response.status_code,
        )

    def _transport_error(self, exc: httpx.HTTPError) -> EndpointError:
        return EndpointError(
            f"cannot reach {redact(self.settings.base_url)}: {type(exc).__name__}: "
            f"{redact(str(exc))}"
        )


def _reasoning_field(message: Mapping[str, Any]) -> str:
    # Servers disagree on the name: current vLLM uses "reasoning", older
    # releases and several hosted APIs use "reasoning_content".
    return str(message.get("reasoning") or message.get("reasoning_content") or "")


def _refuse_fragment(finish_reason: str | None) -> None:
    if finish_reason in _GAVE_UP:
        raise EndpointError(
            f"the server stopped before the answer was finished (finish reason {finish_reason!r}). "
            "It may be restarting or may have been told to abort its requests; check its log and "
            "try again"
        )


def _parse_event(data: str) -> dict[str, Any]:
    try:
        event = json.loads(data)
    except json.JSONDecodeError as exc:
        raise EndpointError("the server sent a malformed stream event") from exc
    if not isinstance(event, dict):
        raise EndpointError("the server sent a malformed stream event")
    if error := event.get("error"):
        text = error.get("message") if isinstance(error, dict) else error
        raise EndpointError(f"the server failed mid-stream: {redact(str(text))[:_MAX_ERROR_CHARS]}")
    return event


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None
