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
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(hf_|sk-(?:ant-|proj-)?|gh[pousr]_|github_pat_|xox[abprs]-)[\w-]{8,}"), MASK),
    (re.compile(r"\bA(?:KIA|SIA)[0-9A-Z]{16}\b"), MASK),
    # A PEM block may have been cut off, so the end marker is optional.
    (
        re.compile(
            r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----.*?"
            r"(?:-----END [A-Z ]{0,30}PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
        MASK,
    ),
    (re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]*"), MASK),
    (
        re.compile(
            r"""(authorization["']?\s{0,4}[:=]\s{0,4}["']?(?:Bearer|Basic)\s+)[^\s"',;]+""",
            re.IGNORECASE,
        ),
        rf"\1{MASK}",
    ),
    # Elsewhere, "Bearer authentication" is prose; a token this long contains a digit or symbol.
    (
        re.compile(r"\b(Bearer|Basic)\s+(?=[\w.~+/=-]*[\d.~+/=_-])[\w.~+/=-]{8,}", re.IGNORECASE),
        rf"\1 {MASK}",
    ),
    # user:password@host inside URLs
    (re.compile(r"(://[^\s/:@]+:)[^\s/@]+(@)"), rf"\1{MASK}\2"),
    # key=value, key: value and "key": "value" pairs whose key names a secret.
    # A space before the colon is prose ("Invalid password : local database").
    # The match starts at the key word itself: allowing an arbitrary prefix here
    # makes the search quadratic on long unbroken strings.
    (
        re.compile(
            r"""((?:(?:passw(?:or)?d|secret|api[_-]?key|access[_-]?key)[\w-]{0,32}"""
            r"""|(?<![a-z0-9])token)["']?(?:\s*=|:)\s*["']?)([^\s"'&,;}]{4,})""",
            re.IGNORECASE,
        ),
        rf"\1{MASK}",
    ),
)


def is_secret_key(name: str) -> bool:
    """Whether a setting with this name should never be displayed."""
    return bool(_SECRET_KEY.search(_CAMEL.sub("_", name).replace("-", "_")))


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
