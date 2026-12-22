"""Web search as an additional source of passages."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from artifish.config import WebSettings
from artifish.errors import ConfigError, EndpointError
from artifish.fsio import sha256_text
from artifish.rag.retrieve import Passage
from artifish.redact import MASK, redact

SERPAPI_URL = "https://serpapi.com/search.json"
_ERROR_CHARS = 200


class _RedactRequests(logging.Filter):
    """httpx logs each URL at INFO, and SerpApi takes its key in the URL."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), ()
        return True


_REDACT_REQUESTS = _RedactRequests()


def search(settings: WebSettings, query: str) -> list[Passage]:
    """Search with the configured provider. ``source`` of a passage is its URL.

    Providers rank results without a comparable score, so ``score`` is the
    reciprocal rank.
    """
    if settings.provider == "none":
        raise ConfigError("web search is off; set web.provider to serpapi or searxng")
    if not query.strip():
        return []
    if settings.provider == "serpapi":
        rows = _serpapi(settings, query)
    else:
        rows = _searxng(settings, query)
    passages: list[Passage] = []
    for row in rows:
        url, title, text = (str(row.get(key) or "").strip() for key in ("url", "title", "text"))
        # Anything else, such as javascript:, must not become a link in the chat.
        if url.startswith(("http://", "https://")) and (title or text):
            body = "\n".join(filter(None, (title, text)))
            passages.append(Passage(body, url, 1.0 / (len(passages) + 1), sha256_text(url)[:32]))
    return passages[: settings.max_results]


def _serpapi(settings: WebSettings, query: str) -> list[dict[str, Any]]:
    if settings.serpapi_key is None:
        raise ConfigError("web.provider is serpapi but web.serpapi_key is not set")
    key = settings.serpapi_key.get_secret_value()
    params = {"engine": "google", "q": query, "num": str(settings.max_results), "api_key": key}
    body = _get("SerpApi", SERPAPI_URL, params, settings, secret=key)
    return [
        {"url": row.get("link"), "title": row.get("title"), "text": row.get("snippet")}
        for row in _rows(body, "organic_results")
    ]


def _searxng(settings: WebSettings, query: str) -> list[dict[str, Any]]:
    base = (settings.searxng_url or "").rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ConfigError("web.provider is searxng but web.searxng_url is not an http(s) URL")
    body = _get("SearXNG", f"{base}/search", {"q": query, "format": "json"}, settings)
    return [
        {"url": row.get("url"), "title": row.get("title"), "text": row.get("content")}
        for row in _rows(body, "results")
    ]


def _rows(body: dict[str, Any], key: str) -> list[dict[str, Any]]:
    rows = body.get(key) or []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _get(
    name: str, url: str, params: dict[str, str], settings: WebSettings, *, secret: str = ""
) -> dict[str, Any]:
    logger = logging.getLogger("httpx")
    if _REDACT_REQUESTS not in logger.filters:
        logger.addFilter(_REDACT_REQUESTS)
    try:
        response = httpx.get(url, params=params, timeout=settings.timeout_s)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        # The exception text can hold the URL and with it the key, so report
        # only its type and do not chain it.
        raise EndpointError(f"{name} search failed: {type(exc).__name__}") from None
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code != 200:
        detail = body.get("error") if isinstance(body, dict) else None
        text = str(detail or response.reason_phrase)[:_ERROR_CHARS]
        if secret:
            text = text.replace(secret, MASK)
        hint = (
            "; enable 'json' under search.formats in the SearXNG settings"
            if name == "SearXNG" and response.status_code == 403
            else ""
        )
        raise EndpointError(
            f"{name} search failed: HTTP {response.status_code} {redact(text)}{hint}",
            status=response.status_code,
        )
    if not isinstance(body, dict):
        raise EndpointError(f"{name} search failed: the reply is not a JSON object")
    return body
