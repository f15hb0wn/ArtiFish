"""Keep credentials out of logs, error messages, run manifests and training data.

Three kinds of credentials are recognised: values with a known shape, such as an
AWS key; the user part of a URL; and values assigned to a name such as
``password``. For the last kind, code that only says where a secret comes from
(``password=args.password``) stays readable. In case of doubt a password is
masked, while a token has to look generated, since "token:" is common in prose.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

MASK = "[REDACTED]"

_SECRET_KEY = re.compile(
    r"(passw|passphrase|secret(?!ar)|api_?key|access_?key|private_?key|credential|authorization"
    r"|(^|_)(token|pat|pwd|auth)$)",
    re.IGNORECASE,
)
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

# --- values with a known shape ------------------------------------------------

_SHAPES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Long enough to pass over hf_transfer and hf_hub_download, which are code.
    (re.compile(r"\bhf_[A-Za-z0-9]{10,}"), MASK),
    # Style sheets have names such as sk-estimator-doc-link; keys contain a digit.
    (re.compile(r"\bsk-(?=[\w-]*\d)[\w-]{8,}"), MASK),
    (re.compile(r"\b(?:gh[pousr]_|github_pat_|xox[abprs]-)[\w-]{8,}"), MASK),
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
    # A variable or a placeholder may stand where the token goes.
    (
        re.compile(
            r"""(authorization["']?\s{0,4}[:=]\s{0,4}["']?(?:Bearer|Basic)\s+)(?![<{$])[^\s"',;]+""",
            re.IGNORECASE,
        ),
        rf"\1{MASK}",
    ),
    # Elsewhere, "bearer authentication" and "basic end-to-end test" are prose.
    (
        re.compile(r"\b(Bearer)\s+(?=[\w.~+/-]*[\d=])[\w.~+/=-]{8,}", re.IGNORECASE),
        rf"\1 {MASK}",
    ),
    (
        re.compile(
            r"\b((?i:Basic))\s+(?=[A-Za-z+/]*(?:[\d=]|(?<=[a-z])[A-Z]))"
            r"(?:[A-Za-z0-9+/]{4})+(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=|(?<=[A-Za-z0-9+/]{8}))"
            r"(?![\w+/=\[-])"
        ),
        rf"\1 {MASK}",
    ),
)

# --- user:password@host in URLs -----------------------------------------------

# The last "@" ends the user part. Digits and a separator after the colon are a
# port, as in "http://host:80,bob@corp.example". "?" and "#" should be escaped in
# a password, but in the database addresses found in logs they often are not.
_USERINFO = re.compile(
    r"""(https?)?://([^\s/?#:"'`,;=&|<>(){}\[\]]*)"""
    r"""(?::(?!\d{1,5}[?#,;&|<>)])([^\s/"`]*))?@""",
    re.IGNORECASE,
)


def _mask_userinfo(match: re.Match[str]) -> str:
    scheme, user, password = match[1] or "", match[2], match[3]
    if password and MASK not in password:
        return f"{scheme}://{user}:{MASK}@"
    if scheme and user and not password:  # a token given as the user name
        return f"{scheme}://{MASK}{'' if password is None else ':'}@"
    return match[0]


# --- values assigned to a name ------------------------------------------------

_NAME = r"(?:passw(?:or)?d|passphrase|secret(?!ar)|(?:api|access|private)[_-]?key)"
_ENTITY = r"&(?:quot|apos|\#34|\#39);"

# A name, a closing quote or bracket, and a "=" or ":". A space before the colon
# is prose ("Invalid password : local database"). The match starts at the word
# itself: allowing any prefix would make the search quadratic.
_KEY = re.compile(
    rf"""(?P<name>
        {_NAME}[\w-]{{0,32}}
      | (?P<token>(?:(?<![a-z0-9]) | (?-i:(?<=[a-z0-9])(?=T))) token)
      | (?P<pwd>pwd)
    )
    (?P<quote>\\{{0,3}}["'] | {_ENTITY})? \]?
    (?P<sign>[ \t]*(?:={{1,3}}>? | :=) | :(?:[ \t]*&?str(?:ing)?[ \t]*=)?)
    (?P<gap>[ \t]*)""",
    re.IGNORECASE | re.VERBOSE,
)

# N'...' is SQL, b"..." and the like are Python.
_OPEN = re.compile(
    rf"""[bfnru]{{0,2}}(?:(\\{{0,3}})("{{1,3}}|'{{1,3}})|({_ENTITY}))""", re.I | re.X
)
_BEFORE_OPENING = re.compile(r"""(?:\A|[^\w"'\\])[bfru]{0,2}\\{0,3}\Z""", re.IGNORECASE)
_VALUE_START = re.compile(r"\w|\[REDACTED\]")
_QUOTES = {q: re.compile(rf"(?<!\\)(\\*)({q}+)|\n") for q in "\"'"}

_BARE = re.compile(r"""[^\s"'&,;}]{4}""")
_REST = re.compile(r"""[^\s"'&,;}]*""")
# ODBC puts values with special characters in braces and doubles a "}" in them.
_BRACED = re.compile(r"\{((?:[^}\n]|\}\})*+)")
_OBJECT = re.compile(r"""\{(?:\s|\}|\Z|["'][\w-]+["']\s*:|[\w$-]+:\s)""")
# The value may be alone on the line after "Your new password:".
_NEXT_LINE = re.compile(r"""\r?\n\s*((?=\S*\d)[^\s"'&;:=<>()\[\]{}]{4,}+)[ \t]*(?=\r?\n|\Z)""")
# An empty value, as in "PWD= USER=root" and "--password= --user x".
_NEXT_PAIR = re.compile(r"--\w|[a-z_][\w.-]*=[^\s=]", re.IGNORECASE)
_GENERATED = re.compile(r"""(?=[^\s"'&,;}]{6})[^\s"'&,;}]{0,200}\d|[a-z-]{20}""", re.IGNORECASE)

_WORD = re.compile(r"\w{1,99}")
_AFTER_VALUE = re.compile(r"""[\s\\"'&,;:/`<)\]}]|\Z""")

# What a program or a manual writes in place of the secret itself.
_TEMPLATE = re.compile(
    rf"\$\{{[\w.]+\}} | \{{\{{[^{{}}\n]*\}}\}} | %(?:\(\w+\))?[-\d.]*[a-z]"
    rf"| \{{[\w.]*(?:{_NAME}|token)\w*(?:![ars])?\}}",
    re.IGNORECASE | re.VERBOSE,
)
_REFERENCE = re.compile(
    rf"""(?:
        \$\([a-z]                                     # $(cat file)
      | (?=[\w.]*[._]) [a-z_][\w.]*+ [(\[]            # os.getenv(  new_password(
      | [a-z_]*+ (?<=(?-i:[a-z]{{2}})) (?:\[|\((?!\d))  # getpass(  Optional[
      | \w*+ (?<=(?-i:[a-z]{{4}})) \((?!\d)            # b64encode(
      | </?[a-z][\w-]*[\s/>]                          # <input  </label>  <password>
      | (?:
            (?:[a-z_]\w*(?:\.|->|::))+ [a-z_]*(?:{_NAME}|token|pwd)[a-z_]*  # self.db_password
          | \$[a-z_]*(?:{_NAME}|token)[a-z_]*         # $DB_PASSWORD
          | str | string | secretstr | bytes | text | integer | bool | boolean
          | true | false | none | null | nil | undefined | optional | required | await | lambda
        ) (?=[\s"'&,;:=|()\[\]}}<!?`] | \.(?:\s|\Z) | \Z)
    )""",
    re.IGNORECASE | re.VERBOSE,
)
# PWD is also the working directory, as in the lines sudo writes.
_DIRECTORY = re.compile(
    r"""\.{0,2}/ | \.{1,2}\\ | \\\\ | [a-z]:[\\/] | [~`]
      | %[a-z_]+% | \$(?:[({] | [a-z_]+(?=[\s"'/;)]|\Z))""",
    re.IGNORECASE | re.VERBOSE,
)


def _mask_values(text: str) -> str:
    out = []
    done = position = 0
    while key := _KEY.search(text, position):
        start, position = _value(text, key, done)
        if start < position:
            out += [text[done:start], MASK]
            done = position
    return "".join(out) + text[done:]


def _value(text: str, key: re.Match[str], done: int) -> tuple[int, int]:
    """Where the secret after ``key`` is; an empty range, to go on from, if there is none.

    ``done`` is the end of the previous secret. Quotes before it will be gone.
    """
    start, sign = key.end(), key["sign"]
    nothing = (start, start)
    if sign == ":" and (line := _NEXT_LINE.match(text, start)):
        return line.span(1)
    if sign == "=" and key["gap"] and _NEXT_PAIR.match(text, start):
        return nothing
    if opened := _OPEN.match(text, start):
        start, end = opened.end(), _closing_quote(text, opened)
        ends_prompt = _closes_earlier_quote(key, opened, done)
        directory = key["pwd"] and _DIRECTORY.match(text, start)
        # A parser compares its tokens with "+" and "EOF".
        lexeme = key["token"] and "==" in sign and not _GENERATED.match(text, start)
        if ends_prompt or directory or lexeme or _TEMPLATE.fullmatch(text, start, end):
            return nothing
        return start, end
    if (template := _TEMPLATE.match(text, start)) and _AFTER_VALUE.match(text, template.end()):
        return template.end(), template.end()
    if text.startswith("{", start):
        odbc = sign == "=" and not key["gap"] and not key["quote"]
        braced = _BRACED.match(text, start) if odbc and not _OBJECT.match(text, start) else None
        return braced.span(1) if braced else nothing
    if not _BARE.match(text, start) or (sign == ":" and text.startswith("//", start)):
        return nothing
    if text.startswith(f"{MASK}@", start):  # http://token:[REDACTED]@host
        return nothing
    if reference := _REFERENCE.match(text, start):
        return reference.end(), reference.end()
    if key["pwd"] and _DIRECTORY.match(text, start):
        return nothing
    if _repeats_name(key, start, done):
        return nothing
    spaced = bool(key["gap"]) or sign[0].isspace()
    prose = (key["token"] and spaced) or (key["pwd"] and sign == ":") or "==" in sign
    if prose and not _GENERATED.match(text, start):
        return nothing
    end = _REST.match(text, start).end()  # type: ignore[union-attr]
    while end > start and text[end - 1] == "\\" and text[end : end + 1] in ("\\", '"', "'"):
        end -= 1  # these backslashes belong to the quote
    return start, end


def _repeats_name(key: re.Match[str], start: int, done: int) -> bool:
    """Whether the value is the variable the key is named after: ``db_password=db_password``."""
    text = key.string
    if not (word := _WORD.match(text, start)) or not _AFTER_VALUE.match(text, word.end()):
        return False
    end = key.end("name")
    begin = end - len(word[0])
    return done <= begin <= key.start() and text[begin:end].lower() == word[0].lower()


def _closes_earlier_quote(key: re.Match[str], quote: re.Match[str], done: int) -> bool:
    """Whether the quote ends a string that contains the key, as in ``input("Password:")``."""
    text = key.string
    if key["quote"] or _VALUE_START.match(text, quote.end()):
        return False
    earlier = text.rfind(quote[2] or quote[3], done, key.start())
    if earlier < 0 or "\n" in text[earlier : key.start()]:
        return False
    return bool(_BEFORE_OPENING.search(text[max(done, earlier - 7) : earlier]))


def _closing_quote(text: str, opened: re.Match[str]) -> int:
    """Where the quoted value ends: at the matching quote, or with the line if it was cut off."""
    start = opened.end()
    if opened[3]:
        end = re.compile(rf"{opened[3]}|[<\n]").search(text, start)
        return end.start() if end else len(text)
    depth, size = len(opened[1]), len(opened[2])
    if size == 2 and re.match(r"""[\s.,;:+|&/>)\]}]|\Z""", text[start : start + 1]):
        return start  # an empty value, unlike the doubled quotes in a CSV cell
    for found in _QUOTES[opened[2][0]].finditer(text, start):
        if not found[2]:
            return found.start()
        slashes, quotes = len(found[1]), len(found[2])
        if slashes < depth:  # the string around the value ends
            return found.start()
        if slashes % (2 * depth + 2) != depth:
            quotes -= 1  # the first one is escaped
        # SQL and CSV write a quote inside the value twice.
        if quotes % (2 * size) >= size:
            return found.end() - size - depth
    return len(text)


def is_secret_key(name: str) -> bool:
    """Whether a setting with this name should never be displayed."""
    return bool(_SECRET_KEY.search(_CAMEL.sub("_", name).replace("-", "_")))


def redact(text: str) -> str:
    """Mask anything in ``text`` that looks like a credential."""
    for pattern, replacement in _SHAPES:
        text = pattern.sub(replacement, text)
    return _mask_values(_USERINFO.sub(_mask_userinfo, text))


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
