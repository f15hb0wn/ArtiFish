"""Server routes that sit outside the chat API: health, model cards, adapters."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from artifish.config import EndpointSettings, is_loopback
from artifish.errors import ConfigError, EndpointError
from artifish.redact import redact

API_KEY_ENV = "VLLM_API_KEY"


def endpoint_settings(
    base: EndpointSettings,
    *,
    base_url: str | None = None,
    timeout_s: float | None = None,
) -> EndpointSettings:
    """``base`` with overrides, using the server's own key variable as a fallback.

    A deployment normally keeps the key in ``VLLM_API_KEY`` for vLLM itself, and
    asking for the same secret twice invites a mismatch.
    """
    values = dict(base)
    if base_url is not None:
        values["base_url"] = base_url
    if timeout_s is not None:
        values["timeout_s"] = timeout_s
    if values["api_key"] is None and (key := os.environ.get(API_KEY_ENV)):
        values["api_key"] = SecretStr(key)
    try:
        settings = EndpointSettings.model_validate(values)
        httpx.URL(settings.base_url)
    except ValidationError as exc:
        problems = "; ".join(str(e["msg"]) for e in exc.errors(include_input=False))
        raise ConfigError(f"invalid endpoint: {problems}") from None
    except httpx.InvalidURL:
        # The original message can quote a part of the password.
        raise ConfigError(
            "invalid endpoint: the URL cannot be parsed. If it contains a password, "
            "percent-encode the characters / ? # and @ in it"
        ) from None
    return settings


def server_root(base_url: str) -> str:
    """``http://host:8000/v1`` serves health checks at ``http://host:8000``."""
    return re.sub(r"/v\d+$", "", base_url.rstrip("/"))


def _api_prefix(base_url: str) -> str:
    return base_url[len(server_root(base_url)) :]


def is_private(settings: EndpointSettings) -> bool:
    """Whether the endpoint is only reachable from this machine."""
    return is_loopback(httpx.URL(settings.base_url).host)


def http_client(settings: EndpointSettings) -> httpx.Client:
    """A plain client for the server root, authenticated like the chat client."""
    headers = {"User-Agent": "artifish"}
    if settings.api_key is not None:
        headers["Authorization"] = f"Bearer {settings.api_key.get_secret_value()}"
    return httpx.Client(
        base_url=server_root(settings.base_url),
        headers=headers,
        timeout=httpx.Timeout(settings.timeout_s, connect=min(10.0, settings.timeout_s)),
    )


def request(
    settings: EndpointSettings, method: str, path: str, *, body: dict[str, Any] | None = None
) -> httpx.Response:
    """One request with no retries: a check or an adapter load must report what happened."""
    try:
        with http_client(settings) as http:
            response = http.request(method, path, json=body)
    except httpx.HTTPError as exc:
        raise transport_error(settings, exc) from exc
    if response.status_code >= 400:
        raise status_error(path, response)
    return response


def model_cards(settings: EndpointSettings) -> list[dict[str, Any]]:
    """Entries of ``/v1/models``, with ``root`` and ``parent`` where vLLM supplies them."""
    path = f"{_api_prefix(settings.base_url)}/models"
    try:
        payload = request(settings, "GET", path).json()
    except ValueError as exc:
        raise EndpointError(f"{path} did not return JSON") from exc
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise EndpointError(f"{path} returned an unexpected body")
    return [card for card in data if isinstance(card, dict) and "id" in card]


def transport_error(settings: EndpointSettings, exc: httpx.HTTPError) -> EndpointError:
    detail = redact(str(exc))
    return EndpointError(
        f"cannot reach {redact(settings.base_url)}: {type(exc).__name__}"
        + (f": {detail}" if detail else "")
    )


def status_error(path: str, response: httpx.Response) -> EndpointError:
    """Relay the server's own explanation; ``response`` must already be read."""
    try:
        payload = response.json()
    except ValueError:
        text = response.text
    else:
        detail = payload.get("error", payload) if isinstance(payload, dict) else payload
        text = str(detail.get("message") or detail) if isinstance(detail, dict) else str(detail)
    return EndpointError(
        f"{path} returned HTTP {response.status_code}: {redact(text)[:400] or '(empty body)'}",
        status=response.status_code,
    )
