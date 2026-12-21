"""Keep credentials out of logs, error messages and run manifests."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

MASK = "[REDACTED]"

_SECRET_KEY = re.compile(
    r"(passw|secret|api_?key|access_?key|private_?key|credential|authorization"
    r"|(^|_)(token|pat|pwd|auth)$)",
    re.IGNORECASE,
)

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(hf_|sk-(?:ant-|proj-)?|gh[pousr]_|github_pat_|xox[abprs]-)[\w-]{8,}"), MASK),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), MASK),
    (re.compile(r"\b(Bearer|Basic)\s+[\w.~+/=-]{8,}", re.IGNORECASE), rf"\1 {MASK}"),
    # user:password@host inside URLs
    (re.compile(r"(://[^\s/:@]+:)[^\s/@]+(@)"), rf"\1{MASK}\2"),
    # key=value and "key": "value" pairs whose key names a secret
    (
        re.compile(
            r"""((?:[\w-]*(?:passw(?:or)?d|secret|api[_-]?key|access[_-]?key)[\w-]*"""
            r"""|[\w-]*[_-]token|token)["']?\s*[=:]\s*["']?)([^\s"'&,;}]{4,})""",
            re.IGNORECASE,
        ),
        rf"\1{MASK}",
    ),
)


def is_secret_key(name: str) -> bool:
    """Whether a setting with this name should never be displayed."""
    return bool(_SECRET_KEY.search(name))


def redact(text: str) -> str:
    """Mask anything in ``text`` that looks like a credential."""
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_mapping(value: Any) -> Any:
    """Recursively mask secret-named keys and secret-looking strings."""
    if isinstance(value, Mapping):
        return {
            k: (MASK if v not in (None, "") else v)
            if isinstance(k, str) and is_secret_key(k)
            else redact_mapping(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_mapping(v) for v in value]
    return redact(value) if isinstance(value, str) else value


class RedactingFormatter(logging.Formatter):
    """Formats the whole record, traceback included, and then redacts it."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def configure_logging(level: int | str = logging.INFO) -> None:
    """Log to stderr with redaction. Safe to call more than once."""
    logger = logging.getLogger("artifish")
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    stream = logging.StreamHandler()
    stream.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(stream)
