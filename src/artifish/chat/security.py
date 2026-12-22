"""Rules for who can reach the web UI and what its pages may load."""

from __future__ import annotations

import hmac
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any
from urllib.parse import urlsplit

from artifish.config import ChatSettings, is_loopback
from artifish.errors import ConfigError

MIN_PASSWORD_CHARS = 12
# Tried first by every scanner; "changme" shipped in ArtiFish 0.1.
_DEFAULT_PASSWORDS = frozenset(
    {"changeme", "changme", "admin", "administrator", "password", "passw0rd", "letmein", "artifish"}
)

# Gradio's own pages need inline scripts and styles. Everything else is limited
# to this server, so nothing an answer contains can load or send data elsewhere.
CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline' 'unsafe-eval'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "media-src 'self' data: blob:",
        "font-src 'self' data:",
        "connect-src 'self'",
        "worker-src 'self' blob:",
        "frame-src 'none'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    )
)
_HEADERS = (
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode()),
    (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"),
)

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]


def check_exposure(chat: ChatSettings) -> None:
    """Refuse to start in a way that hands the model and documents to strangers."""
    username, password = _credentials(chat)
    if not username and not password:
        if is_loopback(chat.host):
            return
        raise ConfigError(
            f"chat.host {chat.host} can be reached by other machines; set chat.username and "
            "chat.password, or use 127.0.0.1 and an SSH tunnel"
        )
    if not username or not password:
        missing = "chat.password" if username else "chat.username"
        raise ConfigError(f"{missing} is not set; login needs both chat.username and chat.password")
    # "Password1!" is the same guess as "password".
    core = password.lower().strip("0123456789!?.@#$*-_ ")
    if core in _DEFAULT_PASSWORDS or password.lower() in _DEFAULT_PASSWORDS:
        raise ConfigError("chat.password is a well-known default; choose another")
    if len(password) < MIN_PASSWORD_CHARS:
        raise ConfigError(f"chat.password must have at least {MIN_PASSWORD_CHARS} characters")
    if password.lower() == username.lower():
        raise ConfigError("chat.password must differ from chat.username")


def _credentials(chat: ChatSettings) -> tuple[str, str]:
    """Username and password, where nothing but spaces counts as not set."""
    password = chat.password.get_secret_value() if chat.password else ""
    return (chat.username or "").strip(), password if password.strip() else ""


def login_check(chat: ChatSettings) -> Callable[[str, str], bool] | None:
    """The login function for Gradio, or None when no login is configured."""
    username, password = (part.encode() for part in _credentials(chat))
    if not username or not password:
        return None

    def allowed(given_name: str, given_password: str) -> bool:
        # Compare both always, so timing does not reveal a correct username.
        name_ok = hmac.compare_digest(given_name.encode(), username)
        return hmac.compare_digest(given_password.encode(), password) and name_ok

    return allowed


class PageGuard:
    """ASGI middleware that adds security headers and, with ``local_only``,
    rejects requests that did not start on this machine's own pages.

    A server without a login trusts everyone who can connect, and that includes
    any web site the user has open: it can send requests to 127.0.0.1, or point
    its own domain name there and read the replies too.
    """

    def __init__(self, app: Any, *, local_only: bool) -> None:
        self._app = app
        self._local_only = local_only

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        async def send_with_headers(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", ()), *_HEADERS]
            await send(message)

        if self._local_only and not _addressed_locally(scope):
            await send_with_headers({"type": "http.response.start", "status": 421, "headers": []})
            await send_with_headers(
                {"type": "http.response.body", "body": b"open this page through localhost\n"}
            )
            return
        await self._app(scope, receive, send_with_headers)


def _addressed_locally(scope: Scope) -> bool:
    headers = dict(scope["headers"])
    if not _is_local(b"//" + headers.get(b"host", b"")):
        return False
    return b"origin" not in headers or _is_local(headers[b"origin"])


def _is_local(url: bytes) -> bool:
    try:
        name = urlsplit(url.decode("latin-1")).hostname or ""
    except ValueError:
        return False
    return is_loopback(name)
