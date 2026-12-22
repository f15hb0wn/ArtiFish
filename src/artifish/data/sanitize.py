"""Pseudonymise security logs before they are used for training.

A tuned model can repeat what it was trained on, so real addresses, accounts
and customer names must be gone before training, while the *relations* between
them (the same host logging in twice) must survive or the data teaches nothing.

Each real value therefore maps to one stand-in for the whole run, chosen with a
keyed hash. The key is random unless the caller gives one, and it is never
written anywhere: whoever holds it could test guesses against the output.

The work is done in two passes. :meth:`Sanitizer.learn` reads the whole corpus
first, so that a user named in one record is also replaced in the free text of
another, and so that no stand-in is ever equal to a real value.

What is replaced: IPv4, IPv6 and MAC addresses, e-mail addresses, hosts under
the given internal domains, names given by the caller or found in user, host
and organisation fields, and credentials. Anything else, such as personal names
in prose, phone or serial numbers and public domains, is out of reach of pattern matching
and has to be listed by the caller.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import re
import secrets
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, NamedTuple

from artifish.data.schema import ROLES, is_encodable
from artifish.errors import ConfigError
from artifish.redact import MASK, is_secret_key, redact

MIN_SALT_BYTES = 16


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# --- which fields hold names --------------------------------------------------

_USER_FIELDS = _words(
    "user username usrname usr suser duser srcuser dstuser sourceuser destinationuser "
    "sourceusername destinationusername targetusername subjectusername account accountname "
    "login loginname logonname samaccountname userprincipalname upn fullname displayname"
)
_ORG_FIELDS = _words(
    "org orgname organization organisation organizationname organisationname company companyname "
    "customer customername tenant tenantname userdomain targetdomainname subjectdomainname"
)
#: These can also hold a public web site, so a dotted value is only replaced
#: when its domain is listed.
_HOST_FIELDS = _words("host hostname shost dhost srchost dsthost clienthostname serverhostname")
_MACHINE_FIELDS = _words("computer computername workstation workstationname devname devicename")

#: Names shared by countless installations. They identify nobody, carry meaning
#: ("root logged in") and as ordinary words would damage unrelated text. They
#: are still replaced when the caller lists them explicitly.
_GENERIC = _words(
    "root admin administrator administrators system user users guest nobody anonymous daemon "
    "operator service test unknown none null nil n/a na default localhost localdomain local "
    "network localsystem builtin workgroup everyone www www-data web mail smtp imap ns dns ftp "
    "api vpn proxy gateway firewall router switch server client host database postgres mysql "
    "oracle nginx apache sshd ssh sudo cron info support sales noreply no-reply postmaster "
    "webmaster hostmaster abuse security git true false yes no message example "
    "trace debug info notice warn warning error critical fatal alert "
    # The accounts of every Unix system.
    "bin sys sync games man lp news uucp list irc backup syslog messagebus login "
    # Usual variable names, since training data holds code such as f(user=name).
    "name value data key row item line field record event match result self str string text msg"
) | {
    *("nt authority", "nt service", "local service", "network service", "window manager"),
    # Windows logs groups in the same fields as users.
    *("domain admins", "domain users", "domain guests", "domain computers", "domain controllers"),
    *("enterprise admins", "schema admins", "authenticated users", "power users"),
    *("remote desktop users", "backup operators", "account operators", "server operators"),
}

#: Keys of a training example, of a log record and of a parser row that the
#: code looks up. Renaming one would break the example.
_STRUCTURE = _words(
    "messages role content meta family task source name tool_calls tool_call_id function "
    "arguments type id message streamName Product Message Code Test"
)

# A parameter called "password" in a tool schema holds a definition, not a
# password. Only the sample values inside it can be one.
_SCHEMA_MAPS = ("properties", "$defs", "definitions")
_SCHEMA_SAMPLES = ("default", "const", "example", "examples")
_SCHEMA_KEYWORDS = _words(
    "type description title default const example examples enum format pattern minLength maxLength "
    "minimum maximum exclusiveMinimum exclusiveMaximum multipleOf items prefixItems minItems "
    "maxItems uniqueItems contains properties required additionalProperties patternProperties "
    "propertyNames minProperties maxProperties anyOf oneOf allOf not if then else $ref $defs $id "
    "$schema $comment definitions nullable readOnly writeOnly deprecated contentEncoding "
    "contentMediaType strict"
)

# --- patterns -------------------------------------------------------------------

_NOT_BEFORE_ALNUM = r"(?![^\W_])"
# "%20" and "\n" end in letters or digits, yet a value can start right after them.
_AFTER_ESCAPE = r"(?<=%[0-9A-Fa-f]{2})|(?<=\\[nrtbf])"
_START = rf"(?:(?<![0-9A-Za-z])|{_AFTER_ESCAPE})"

# A fifth group may follow, since tcpdump writes "10.0.0.1.53"; six or more are
# an object identifier rather than an address.
_IPV4 = re.compile(
    rf"(?:(?<!\d)(?<!\d\.)|{_AFTER_ESCAPE})\d{{1,3}}(?:\.\d{{1,3}}){{3}}(?!\d)(?!\.\d+\.\d)"
)
_IPV4_ANYWHERE = re.compile(r"(?<!\d)(?=(\d{1,3}(?:\.\d{1,3}){3})(?!\d))")
# Cloud hosts are commonly named after their address.
_IPV4_DASHED = re.compile(r"(?:(?<=\bip-)|(?<=\bec2-))\d{1,3}(?:-\d{1,3}){3}(?!\d)", re.IGNORECASE)
# Providers name hosts "c-73-12-44-9" and, in reverse, "9-44-12-73". Dates and
# versions look the same, so these only count when the address is known.
_IPV4_JOINED = re.compile(r"(?<!\d)(?=(\d{1,3}([-_])\d{1,3}(?:\2\d{1,3}){2})(?!\d))")
_IPV6_RUN = re.compile(_START + r"(?:[0-9A-Fa-f]{0,4}:){2,10}[0-9A-Fa-f]{0,4}")
_IPV6_END = re.compile(r"(?![0-9A-Za-z])(?!\.\d+\.\d)")
_MAC_RUN = re.compile(
    _START + r"[0-9A-Fa-f]{2}([:-])[0-9A-Fa-f]{2}(?:\1[0-9A-Fa-f]{2}){4,}(?![0-9A-Za-z])"
)
_MAC_DOTTED = re.compile(_START + r"[0-9A-Fa-f]{4}(?:\.[0-9A-Fa-f]{4}){2}(?![0-9A-Za-z])")
_MAC_BARE = re.compile(_START + r"[0-9A-Fa-f]{12}(?![0-9A-Za-z])")
_EMAIL = re.compile(
    r"(?<![\w%+])([\w%+][\w.%+'-]{0,63})@((?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z][A-Za-z0-9-]{0,62})"
    r"(?![A-Za-z0-9-])"
)
# user=jdoe, suser="Jane Doe", and "user": "jdoe" in JSON that was cut short.
_KEY_VALUE = re.compile(r"""([A-Za-z][\w.-]{0,60})=(?:"([^"]*)"|'([^']*)'|([^\s"',;|&)\]}]+))""")
_JSON_PAIR = re.compile(r'"([A-Za-z][\w.-]{0,60})"\s*:\s*"((?:[^"\\]|\\.)*)"')
# The device name after the timestamp of a syslog header. Application logs have
# timestamps too, so without a priority a "program:" has to follow the name.
_TIMESTAMP = (
    r"(?:[A-Z][a-z]{2} +\d{1,2} (?:\d{4} )?\d\d:\d\d:\d\d"
    r"|\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:?\d\d)?)"
)
_HEADER_HOST = re.compile(
    rf"^(?:(<\d{{1,3}}>)(?:1 )?)?{_TIMESTAMP} ([A-Za-z0-9][\w.-]{{0,252}}) (?(1)|(?=[^\s:]*:))",
    re.MULTILINE,
)
_MACHINE_ACCOUNT = re.compile(r"[A-Za-z0-9-]{2,15}\$")
_FULL_HOST = re.compile(r"((?:[\w-]{1,63}\.)+[A-Za-z][\w-]{0,62})\.?(?::\d{1,5})?", re.ASCII)
#: Far more than real names have; bounds the work on hostile text.
_MAX_LABELS = 32
_DOTTED = re.compile(r"[\w-]+(?:\.[\w-]+)+", re.ASCII)
_TOKEN = re.compile(r"[^\W_]+")
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_JSON_COLON = re.compile(r"\s*:\s*")
_JSON_BRACKET = re.compile(r"[\[\]{}]")
_JSON_START = re.compile(r"\{|\[(?=\s*[\"\[{])")

# --- address classes --------------------------------------------------------------


def _v4_networks(*networks: str) -> tuple[ipaddress.IPv4Network, ...]:
    return tuple(map(ipaddress.IPv4Network, networks))


#: Private blocks keep their own range so a model still sees "internal".
_PRIVATE_V4 = _v4_networks("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")
#: Loopback, netmasks, multicast and link-local addresses identify nobody.
_KEPT_V4 = _v4_networks("0.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "224.0.0.0/4", "255.0.0.0/8")
_DOCUMENTATION_V4 = _v4_networks("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
#: The documentation ranges hold 762 hosts. Larger corpora continue in the
#: benchmarking range and then in the reserved class E, neither of them routed.
_OVERFLOW_V4 = _v4_networks("198.18.0.0/15", "240.0.0.0/5")

_DOCUMENTATION_V6 = ipaddress.IPv6Network("2001:db8::/32")
_ULA_V6 = ipaddress.IPv6Network("fc00::/7")
_LINK_LOCAL_V6 = ipaddress.IPv6Network("fe80::/10")
_MAPPED_V6 = (ipaddress.IPv6Network("::ffff:0:0/96"), ipaddress.IPv6Network("64:ff9b::/96"))
#: Only these blocks are in use; "a::b" elsewhere is more likely to be code.
_REPLACED_V6 = (ipaddress.IPv6Network("2000::/3"), _ULA_V6, _LINK_LOCAL_V6, *_MAPPED_V6)

_FAKE_WORDS = {
    "user": sorted(
        _words(
            "alice bob carol dave erin frank grace heidi ivan judy mallory niaj olivia peggy "
            "rupert sybil trent victor walter wendy"
        )
    ),
    "host": ("node", "srv", "ws", "vm"),
    "org": ("samplecorp", "democo", "testworks", "exampleinc"),
    "domain": ("sample", "demo", "lab", "site"),
}


@dataclass(frozen=True)
class Leak:
    """A protected value that is still in the output."""

    row: int
    kind: str
    #: Shortened, because reports end up in terminals and tickets.
    hint: str
    #: False when the value is only part of a longer word ("acme" in "acmevpn").
    exact: bool

    def __str__(self) -> str:
        how = "" if self.exact else " inside a longer word"
        return f"example {self.row}: {self.kind} {self.hint}{how}"


@dataclass(frozen=True)
class SanitizeResult:
    rows: list[dict[str, Any]]
    leaks: list[Leak]
    #: Distinct values replaced per kind (for credentials, texts with a masked one).
    replaced: dict[str, int]


class _Name(NamedTuple):
    kind: str
    canonical: str
    pattern: re.Pattern[str]


class _Span(NamedTuple):
    start: int
    end: int
    text: str
    first: bool = False  #: wins over longer spans


class _JsonObject(list[tuple[str, Any]]):
    """A decoded JSON object that keeps repeated keys, which a dict would lose."""


_DECODER = json.JSONDecoder(object_pairs_hook=_JsonObject)


class Sanitizer:
    """Replaces protected values consistently. Learn everything, then clean."""

    def __init__(
        self,
        *,
        internal_domains: Iterable[str] = (),
        usernames: Iterable[str] = (),
        organisations: Iterable[str] = (),
        salt: bytes | None = None,
    ) -> None:
        if salt is not None and len(salt) < MIN_SALT_BYTES:
            raise ConfigError(f"the salt must have at least {MIN_SALT_BYTES} bytes")
        self._salt = salt or secrets.token_bytes(32)
        self._names: dict[str, _Name] = {}
        self._patterns: set[str] = set()
        #: Names by their first word, so a text is scanned once however many there are.
        self._by_token: dict[str, list[_Name]] = {}
        #: Per kind, every real value met. Stand-ins are never taken from here.
        self._real: dict[str, set[str]] = {}
        #: Machines known by their full name, with the domain each belongs to.
        self._machines: dict[str, str] = {}
        #: First parts of such names that look like an ordinary word.
        self._word_labels: set[str] = set()
        #: Domains seen in host fields that nobody listed as internal.
        self._unlisted: set[str] = set()
        self._public: list[str] = []
        #: Public names that also occurred as an account, a host or an organisation.
        self.kept_names: set[str] = set()
        self._fakes: dict[tuple[str, str], str] = {}
        self._used: set[str] = set()
        self._replaced: Counter[str] = Counter()
        # Longest first, so that a listed sub-domain wins over its parent.
        self._domains = sorted(
            {_clean_domain(d) for d in internal_domains}, key=lambda d: (-len(d), d)
        )
        self._host_pattern = _host_pattern(self._domains)
        for domain in self._domains:
            self._note("domain", domain)
        for kind, values in (("org", organisations), ("user", usernames)):
            for value in values:
                if len(_strip_edges(value)) < 2:
                    raise ConfigError(f"cannot protect {value!r}: use at least two characters")
                self._protect(kind, value)

    def sanitize(self, rows: list[dict[str, Any]]) -> SanitizeResult:
        """Clean a whole corpus and check the result."""
        for row in rows:
            self.learn(row)
        cleaned = [self._clean(row) for row in rows]
        replaced = {kind: count for kind, count in sorted(self._replaced.items()) if count}
        return SanitizeResult(cleaned, self.find_leaks(cleaned), replaced)

    def keep(self, names: Iterable[str]) -> None:
        """Leave these public names alone, such as those of products and vendors.

        Attackers try accounts like "cisco", and replacing that word would also
        rename the product. Names the caller asked to protect are still replaced.
        """
        self._public += [f" {_canonical(name)} " for name in names]

    # --- learning -----------------------------------------------------------------

    def learn(self, value: Any) -> None:
        """Note every protected value in ``value`` (any JSON-like structure)."""
        for path, text in _texts(value):
            self._learn_field(path, text)
            for match in _KEY_VALUE.finditer(text):
                self._learn_field(match[1], match[2] or match[3] or match[4] or "")
            for match in _JSON_PAIR.finditer(text):
                self._learn_field(match[1], match[2].replace("\\\\", "\\"))
            for local, domain in _EMAIL.findall(text):
                self._note("email", f"{local}@{domain}".lower())
                self._note("domain", domain.lower())
                if self._parent(domain):
                    self._protect_unless_generic("user", local)
            self._learn_addresses(text)
            for match in self._host_matches(text):
                label = match[0].split(".")[0]
                if match[0].lower() not in self._domains and not label.startswith("_"):
                    self._protect_unless_generic("host", label)
            for _, host in _HEADER_HOST.findall(text):
                if not _is_address(host) and not self._parent(host):
                    self._protect_machine(host)

    def _learn_field(self, path: str, value: str) -> None:
        """Protect ``value`` if its key says it is a name.

        Both "user.name" and ``{"user": {"name": ...}}`` count as "username".
        """
        words = [re.sub(r"[^a-z]", "", part) for part in path.lower().split(".")]
        keys = {words[-1], "".join(words[-2:])}
        value = value.strip()
        if not value or len(value) > 128 or _is_address(value):
            return
        if keys & _USER_FIELDS:
            # DOMAIN\user and user@domain name two things; protect each on its own.
            domain, _, account = value.rpartition("\\")
            self._protect_unless_generic("user", account.split("@")[0])
            self._protect_unless_generic("org", domain)
        elif keys & _ORG_FIELDS:
            self._protect_unless_generic("org", value)
        elif keys & _MACHINE_FIELDS:
            self._protect_machine(value)
        elif (keys & _HOST_FIELDS and "." not in value) or _MACHINE_ACCOUNT.fullmatch(value):
            self._protect_unless_generic("host", value)
        elif keys & _HOST_FIELDS and (full := _FULL_HOST.fullmatch(value)):
            self._note_unlisted(full[1])

    def _protect_machine(self, value: str) -> None:
        """Protect a machine by its full name and by the first part of it.

        The first part of "mercury.corp.example" could be any word of the
        corpus, so it is only replaced elsewhere if it looks like a name.
        """
        full = _FULL_HOST.fullmatch(value)
        if full is None:
            self._protect_unless_generic("host", value)
            return
        host = full[1].lower()
        label, _, parent = host.partition(".")
        if self._parent(host) or all(part in _GENERIC for part in host.split(".")):
            return
        self._machines[host] = parent
        self._protect("host", host)
        if re.search(r"[\d_-]", label):
            self._protect_unless_generic("host", label)
        elif label not in _GENERIC:
            self._word_labels.add(label)
        self._note_unlisted(host)

    def _note_unlisted(self, host: str) -> None:
        host = host.lower()
        if not self._parent(host):
            parent = host.partition(".")[2]
            self._unlisted.add(parent if "." in parent else host)

    def _learn_addresses(self, text: str) -> None:
        for _, _, mac in _mac_matches(text):
            self._note("mac", _hex_digits(mac))
        for _, _, v4, _ in _ipv4_matches(text):
            self._note("ipv4", str(v4))
        for _, _, v6 in _ipv6_matches(text):
            self._note("ipv6", str(v6))
            if (embedded := _embedded_v4(v6)) is not None:
                self._note("ipv4", str(embedded))

    def _note(self, kind: str, canonical: str) -> None:
        self._real.setdefault(kind, set()).add(canonical)

    def _is_real(self, kind: str, canonical: str) -> bool:
        return canonical in self._real.get(kind, ())

    def _protect_unless_generic(self, kind: str, value: str) -> None:
        value = _strip_edges(value)
        if len(value) < 2 or value.lower() in _GENERIC:
            return
        if _canonical(value) not in self._names and self._is_public(value):
            self.kept_names.add(value.lower())
            return
        if value.isdigit() and len(value) < 5:
            return  # a numeric uid would also match ports, sizes and counts
        self._protect(kind, value)

    def _is_public(self, value: str) -> bool:
        words = f" {_canonical(value)} "
        return any(words in name for name in self._public)

    def _protect(self, kind: str, value: str) -> None:
        value = _strip_edges(value)
        canonical = _canonical(value)
        words = canonical.split()
        # "Acme Corp", "ACME-CORP" and "acmecorp" are one organisation.
        loose = kind == "org" or " " in value
        body = r"[\W_]{0,3}".join(map(re.escape, words)) if loose else re.escape(value.lower())
        if body in self._patterns:
            return
        self._patterns.add(body)
        # One machine can be named as a host in one log and as a domain in the
        # next. The first kind is kept so that it still has a single stand-in.
        kind = self._names[canonical].kind if canonical in self._names else kind
        name = _Name(kind, canonical, re.compile(body + _NOT_BEFORE_ALNUM, re.IGNORECASE))
        self._names[canonical] = name
        self._note("name", canonical)
        for token in {words[0], "".join(words)} if loose else {words[0]}:
            entries = self._by_token.setdefault(token, [])
            entries.append(name)
            entries.sort(key=lambda n: -len(n.canonical))

    # --- cleaning -----------------------------------------------------------------

    def clean(self, value: Any) -> Any:
        """A copy of ``value`` with every protected value replaced."""
        self.learn(value)
        return self._clean(value)

    def _clean(self, value: Any, path: tuple[str | None, ...] = ()) -> Any:
        """``path`` holds the keys that lead to ``value``, with None for a list."""
        if isinstance(value, dict):
            return {
                k if k in _STRUCTURE else self._clean_text(str(k)): self._clean_member(k, v, path)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self._clean(v, (*path, None)) for v in value]
        return self._clean_text(value) if isinstance(value, str) else value

    def _clean_member(self, key: Any, value: Any, path: tuple[str | None, ...]) -> Any:
        if _is_role(key, value):
            return value
        if _is_credential(path, str(key), value):
            self._replaced["credential"] += 1
            return _masked(value, path)
        return self._clean(value, (*path, str(key)))

    def _clean_text(self, text: str) -> str:
        return "".join(
            self._clean_plain(part) if parsed is None else self._clean_json(part)
            for part, parsed in _segments(text)
        )

    def _clean_json(self, text: str) -> str:
        r"""Rewrite the strings of a JSON document and leave its layout alone.

        Editing the raw text would trip over escapes ("\njdoe"), and parsing and
        dumping it again would change spacing that a model is meant to learn.
        """
        out = []
        position = 0
        path: list[str | None] = []  # the key of every object and list that is open
        key = None
        while match := _JSON_STRING.search(text, position):
            out.append(text[position : match.start()])
            for bracket in _JSON_BRACKET.findall(out[-1]):
                if bracket in "[{":
                    path.append(None if bracket == "[" else key)
                    key = None
                else:
                    path.pop()
            literal, position = match[0], match.end()
            decoded = json.loads(literal)
            cleaned = self._clean_text(decoded)
            out.append(literal if cleaned == decoded else _encode_like(literal, cleaned))
            colon = _JSON_COLON.match(text, position)
            if colon is None:
                key = None
                continue
            out.append(colon[0])  # so this string was a key
            position = colon.end()
            key = decoded
            if _names_secret(key) or key in _SCHEMA_SAMPLES:
                value, end = _DECODER.raw_decode(text, position)
                if _is_credential(path, key, value):
                    self._replaced["credential"] += 1
                    out.append(json.dumps(_masked(value, path)))
                    position = end
        return "".join(out) + text[position:]

    def _clean_plain(self, text: str) -> str:
        masked = redact(text)
        self._replaced["credential"] += masked != text
        return self._replace(masked)

    def _replace(self, text: str) -> str:
        spans = _without_overlaps(self._spans(text), len(text))
        if not spans:
            return text
        out = []
        position = 0
        for span in spans:
            # Look again between the replacements: a value there may have been
            # hidden by an overlap, as in "08:00:27:4e:66:a1.db1.corp.example".
            out += [self._replace(text[position : span.start]), span.text]
            position = span.end
        return "".join(out) + self._replace(text[position:])

    def _spans(self, text: str) -> Iterator[_Span]:
        for match in _EMAIL.finditer(text):
            fake = f"{self._name('user', match[1])}@{self._domain(match[2])}"
            yield _Span(*match.span(), _match_case(match[0], fake))
        for start, end, mac in _mac_matches(text):
            if self._is_real("mac", _hex_digits(mac)):
                yield _Span(start, end, self._mac(mac), first=True)
        for match in _MAC_BARE.finditer(text):
            if self._is_real("mac", match[0].lower()):
                yield _Span(*match.span(), self._mac(match[0]))
        for start, end, v4, joint in _ipv4_matches(text):
            yield _Span(start, end, self._ipv4(v4).replace(".", joint))
        for start, end, v4, joint, step in self._joined_ipv4(text):
            yield _Span(start, end, joint.join(self._ipv4(v4).split(".")[::step]))
        for start, end, v6 in _ipv6_matches(text):
            yield _Span(start, end, self._ipv6(v6), first=True)
        for match in self._host_matches(text):
            yield _Span(*match.span(), _match_case(match[0], self._domain(match[0])))
        for start, end, name in self._name_matches(text):
            found = text[start:end]
            if found.lower() in self._machines:
                fake = self._domain(found)
            else:
                fake = self._name(name.kind, name.canonical)
            yield _Span(start, end, _match_case(found, fake), first=" " in found)

    def _joined_ipv4(self, text: str) -> Iterator[tuple[int, int, ipaddress.IPv4Address, str, int]]:
        """Known addresses inside host names; the step is -1 if written in reverse."""
        for match in _IPV4_JOINED.finditer(text):
            octets = [int(octet) for octet in match[1].split(match[2])]
            for step in (1, -1) if max(octets) < 256 else ():
                address = ipaddress.IPv4Address(bytes(octets[::step]))
                if self._is_real("ipv4", str(address)):
                    yield *match.span(1), address, match[2], step
                    break

    def _name_matches(self, text: str) -> Iterator[tuple[int, int, _Name]]:
        for token in _TOKEN.finditer(text):
            for start in _token_starts(text, token):
                for name in self._by_token.get(text[start : token.end()].lower(), ()):
                    if match := name.pattern.match(text, start):
                        yield start, match.end(), name
                        break  # the longest comes first

    def _host_matches(self, text: str) -> Iterator[re.Match[str]]:
        return self._host_pattern.finditer(text) if self._host_pattern else iter(())

    def _parent(self, host: str) -> str | None:
        """The internal domain that ``host`` belongs to."""
        return next((d for d in self._domains if f".{host.lower()}".endswith(f".{d}")), None)

    # --- stand-ins ------------------------------------------------------------------

    def _fake(self, kind: str, canonical: str, make: Callable[[int, int], str]) -> str:
        """The stand-in for one real value, unique and never itself a real value.

        ``make(number, attempt)`` turns a keyed 128-bit number into a candidate.
        """
        key = (kind, canonical)
        if key in self._fakes:
            return self._fakes[key]
        attempt = 0
        while True:
            seed = f"{kind}\0{canonical}\0{attempt}".encode("utf-8", "surrogatepass")
            digest = hmac.new(self._salt, seed, hashlib.sha256).digest()
            fake = make(int.from_bytes(digest[:16]), attempt)
            if fake not in self._used and not self._is_real(kind, fake):
                break
            attempt += 1
        self._used.add(fake)
        self._fakes[key] = fake
        return fake

    def _name(self, kind: str, value: str) -> str:
        canonical = _canonical(value) or value
        known = self._names.get(canonical)
        if known:
            kind = known.kind
        elif value.lower() in _GENERIC or self._is_public(value):
            return value.lower()
        if ("name", canonical) not in self._fakes:
            self._replaced[kind] += 1
        # A stand-in must not contain a real name either: skip "alice" if she exists.
        words = [w for w in _FAKE_WORDS[kind] if w not in self._names] or [f"{kind}-"]
        return self._fake("name", canonical, lambda n, attempt: _word_and_number(words, n, attempt))

    def _domain(self, host: str) -> str:
        """The stand-in for a host or domain, label by label below the domain."""
        host = host.lower()
        base = self._parent(host) or self._machines.get(host) or host
        labels = [label for label in host[: -len(base)].split(".") if label]
        fakes = [w if w.startswith("_") else self._name("host", w) for w in labels]
        if ("domain", base) not in self._fakes:
            self._replaced["domain"] += 1
        words = _FAKE_WORDS["domain"]
        domain = self._fake(
            "domain", base, lambda n, attempt: f"{_word_and_number(words, n, attempt)}.example"
        )
        return ".".join([*fakes, domain])

    def _address(self, kind: str, canonical: str, make: Callable[[int, int], str]) -> str:
        if (kind, canonical) not in self._fakes:
            self._replaced[kind] += 1
        return self._fake(kind, canonical, make)

    def _ipv4(self, address: ipaddress.IPv4Address) -> str:
        private = next((n for n in _PRIVATE_V4 if address in n), None)

        def make(number: int, attempt: int) -> str:
            if private:
                network = private if attempt < 200 else _PRIVATE_V4[0]
            elif attempt < 40:
                network = _DOCUMENTATION_V4[number % 3]
            else:
                network = _OVERFLOW_V4[0 if attempt < 80 else 1]
            offset = (number >> 8) % network.num_addresses
            # Stay clear of .0 and .255, which read as networks and broadcasts.
            return str(network[offset - offset % 256 + 1 + offset % 254])

        return self._address("ipv4", str(address), make)

    def _ipv6(self, address: ipaddress.IPv6Address) -> str:
        embedded = _embedded_v4(address)
        if embedded is not None:
            fake = int(ipaddress.IPv4Address(self._ipv4(embedded)))
            return str(ipaddress.IPv6Address(int(address) - int(embedded) + fake))

        def make(number: int, _attempt: int) -> str:
            if address in _LINK_LOCAL_V6:
                value = (0xFE80 << 112) | number % 2**64
            elif address in _ULA_V6:
                value = (0xFD << 120) | number % 2**120
            else:
                value = int(_DOCUMENTATION_V6.network_address) | number % 2**96
            return str(ipaddress.IPv6Address(value))

        return self._address("ipv6", str(address), make)

    def _mac(self, text: str) -> str:
        digits = _hex_digits(text)
        rest = len(digits) - 2

        def make(number: int, attempt: int) -> str:
            if len(digits) == 12 and attempt < 4:
                return f"00005e0053{number % 256:02x}"  # the documentation range
            # The "locally administered" bit marks these as no vendor's address.
            return f"02{number % 16**rest:0{rest}x}"

        fake = iter(self._address("mac", digits, make))
        copied = "".join(c if c in ":-." else next(fake) for c in text)
        return copied.upper() if text.isupper() else copied

    # --- checking ---------------------------------------------------------------------

    def find_leaks(self, rows: Iterable[Any]) -> list[Leak]:
        """Search finished rows for real values that are still there.

        This also looks inside longer words, where cleaning never replaces
        anything because it could not tell "acmevpn" from "alert".
        """
        leaks: set[Leak] = set()
        words: dict[str, int] = {}
        for number, row in enumerate(rows, start=1):
            for path, text in _texts(row):
                key = path.rsplit(".", maxsplit=1)[-1]
                if redact(text) != text or (text != MASK and _is_secret(key, text)):
                    leaks.add(Leak(number, "credential", MASK, True))
                for kind, value in self._exact_leaks(text):
                    leaks.add(Leak(number, kind, _hint(value), True))
                for address in _IPV4_ANYWHERE.findall(text):
                    if self._is_real("ipv4", address):  # at the end of an object identifier
                        leaks.add(Leak(number, "ipv4", _hint(address), False))
                lowered = text.lower()
                for domain in self._domains:
                    if "." in domain and domain in lowered:
                        # Whole hosts were reported above; this is "xcorp.example".
                        leaks.add(Leak(number, "domain", _hint(domain), False))
                for word in _TOKEN.findall(lowered):
                    words.setdefault(word, number)
        leaks.update(self._embedded_leaks(words))
        found = {leak for leak in leaks if leak.exact or replace(leak, exact=True) not in leaks}
        return sorted(found, key=lambda leak: (not leak.exact, leak.row, leak.kind, leak.hint))

    def kept_domains(self, rows: Iterable[Any]) -> list[str]:
        """Domains from host fields that are still in ``rows``, as nobody listed them."""
        found: set[str] = set()
        for row in rows:
            for _, text in _texts(row):
                for match in _DOTTED.finditer(text.lower()):
                    labels = match[0].split(".")[-_MAX_LABELS:]
                    ends = {".".join(labels[i:]) for i in range(len(labels))}
                    found |= ends & self._unlisted
        return sorted(found)

    def kept_labels(self, rows: Iterable[Any]) -> list[str]:
        """Words in ``rows`` that are also the first part of a machine's full name."""
        words = {w for row in rows for _, text in _texts(row) for w in _TOKEN.findall(text.lower())}
        return sorted((self._word_labels & words) - self._names.keys())

    def _exact_leaks(self, text: str) -> Iterator[tuple[str, str]]:
        for start, end, name in self._name_matches(text):
            yield name.kind, text[start:end]
        for match in _EMAIL.finditer(text):
            if self._is_real("email", match[0].lower()):
                yield "email", match[0]
        for match in self._host_matches(text):
            yield "host", match[0]
        for _, _, mac in _mac_matches(text):
            if self._is_real("mac", _hex_digits(mac)):
                yield "mac", mac
        for match in _MAC_BARE.finditer(text):
            if self._is_real("mac", match[0].lower()):
                yield "mac", match[0]
        for _, _, v4, _ in _ipv4_matches(text):
            if self._is_real("ipv4", str(v4)):
                yield "ipv4", str(v4)
        for start, end, *_ in self._joined_ipv4(text):
            yield "ipv4", text[start:end]
        for _, _, v6 in _ipv6_matches(text):
            if self._is_real("ipv6", str(v6)):
                yield "ipv6", str(v6)

    def _embedded_leaks(self, words: dict[str, int]) -> Iterator[Leak]:
        """Names of four or more letters that are part of a longer word."""
        fakes = {word for fake in self._used for word in _TOKEN.findall(fake)}
        candidates = {w: row for w, row in words.items() if w not in fakes}
        haystack = "\n".join(candidates)
        for name in self._names.values():
            needle = name.canonical.replace(" ", "")
            if len(needle) < 4 or needle not in haystack:
                continue
            for word, row in candidates.items():
                if needle in word and word != needle:
                    yield Leak(row, name.kind, _hint(word), False)


# --- text helpers -------------------------------------------------------------------


def _texts(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Every (dotted key path, plain text) in a structure, with embedded JSON decoded."""
    if isinstance(value, str):
        for part, parsed in _segments(value):
            if parsed is None:
                yield path, part
            else:
                yield from _texts(parsed, path)
    elif isinstance(value, (dict, _JsonObject)):
        for key, member in value.items() if isinstance(value, dict) else value:
            if _is_role(key, member):
                continue
            if key not in _STRUCTURE:
                yield "", str(key)
            yield from _texts(member, f"{path}.{key}")
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item, path)


def _segments(text: str) -> Iterator[tuple[str, Any]]:
    """Split text into plain parts (paired with None) and JSON documents."""
    start = position = 0
    while match := _JSON_START.search(text, position):
        try:
            parsed, end = _DECODER.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            position = match.start() + 1
            continue
        if match.start() > start:
            yield text[start : match.start()], None
        yield text[match.start() : end], parsed
        start = position = end
    if start < len(text):
        yield text[start:], None


def _token_starts(text: str, token: re.Match[str]) -> Iterator[int]:
    """Where a name may begin: after an escape such as ``\\n`` or ``%5C`` as well."""
    start = token.start()
    yield start
    before = text[start - 1 : start]
    if before == "\\" and text[start] in "nrtbf":
        yield start + 1
    elif before == "%" and re.fullmatch(r"[0-9A-Fa-f]{2}", text[start : start + 2]):
        yield start + 2


def _without_overlaps(spans: Iterable[_Span], length: int) -> list[_Span]:
    """Keep the longest of any overlapping spans, in text order.

    MAC and IPv6 addresses and names with a space go first. Colons and spaces
    are never part of a host or e-mail address, so such an overlap only means
    that two values touch, and the longer one would leave half of the other.
    """
    taken = bytearray(length)
    kept = []
    for span in sorted(spans, key=lambda s: (not s.first, s.start - s.end, s.start)):
        if not any(taken[span.start : span.end]):
            taken[span.start : span.end] = b"\1" * (span.end - span.start)
            kept.append(span)
    return sorted(kept)


def _is_role(key: Any, value: Any) -> bool:
    return bool(key == "role" and value in ROLES)


@lru_cache(maxsize=4096)
def _names_secret(key: str) -> bool:
    probe = f'"{key}": "xxxxxxxx"'
    return is_secret_key(key.replace("-", "_")) or redact(probe) != probe


def _is_secret(key: str, value: Any) -> bool:
    """Whether to mask a whole value. Flags such as "passwordExpired": true stay."""
    return value not in (None, "") and not isinstance(value, bool) and _names_secret(key)


def _is_credential(path: Sequence[str | None], key: str, value: Any) -> bool:
    """Like :func:`_is_secret`, for a member of the object that ``path`` leads to."""
    if path and path[-1] in _SCHEMA_MAPS and _is_schema(value):
        return False
    if key in _SCHEMA_SAMPLES and _in_secret_schema(path):
        return _is_secret(str(path[-1]), value)
    return _is_secret(key, value)


def _in_secret_schema(path: Sequence[str | None]) -> bool:
    return len(path) > 1 and path[-2] in _SCHEMA_MAPS and _names_secret(str(path[-1]))


def _is_schema(value: Any) -> bool:
    if isinstance(value, _JsonObject):
        value = dict(value)
    return isinstance(value, dict) and all(
        k in _SCHEMA_KEYWORDS or str(k).startswith("x-") for k in value
    )


def _masked(value: Any, path: Sequence[str | None]) -> Any:
    # "examples" has to stay a list for the schema to be valid.
    is_list = isinstance(value, list) and not isinstance(value, _JsonObject)
    return [MASK] if is_list and _in_secret_schema(path) else MASK


def _encode_like(literal: str, text: str) -> str:
    # Half of a surrogate pair can only be written as an escape.
    return json.dumps(text, ensure_ascii=literal.isascii() or not is_encodable(text))


def _canonical(name: str) -> str:
    return " ".join(_TOKEN.findall(name.lower()))


def _strip_edges(value: str) -> str:
    return re.sub(r"^[\W_]+|[\W_]+$", "", value)


def _match_case(source: str, fake: str) -> str:
    if source.isupper():
        return fake.upper()
    return fake[:1].upper() + fake[1:] if source.istitle() else fake


def _word_and_number(words: Iterable[str], number: int, attempt: int) -> str:
    choices = tuple(words)
    number, suffix = divmod(number, 1000 if attempt < 4 else 1_000_000)
    return f"{choices[number % len(choices)]}{suffix}"


def _hint(value: str) -> str:
    return f"{value[:2]}... ({len(value)} characters)"


def _clean_domain(domain: str) -> str:
    cleaned = domain.strip().lower().removeprefix("*").strip(".")
    if not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*", cleaned):
        raise ConfigError(f"{domain!r} is not a domain name")
    return cleaned


def _host_pattern(domains: list[str]) -> re.Pattern[str] | None:
    if not domains:
        return None
    label = r"(?:[A-Za-z0-9_-]{1,63}\.)"
    # A bare "lan" is a word; only "nas.lan" is certainly a host.
    ends = "|".join(f"{label}{'*' if '.' in d else '+'}{re.escape(d)}" for d in domains)
    return re.compile(
        rf"(?:(?<![A-Za-z0-9])(?<![A-Za-z0-9]\.)|{_AFTER_ESCAPE})(?:{ends})(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


# --- address helpers ------------------------------------------------------------------


def _is_address(value: str) -> bool:
    try:
        ipaddress.ip_address(value.strip("[]"))
    except ValueError:
        return False
    return True


def _ipv4_matches(text: str) -> Iterator[tuple[int, int, ipaddress.IPv4Address, str]]:
    """Addresses worth replacing, with the character that joins their octets."""
    for pattern, joint in ((_IPV4, "."), (_IPV4_DASHED, "-")):
        for match in pattern.finditer(text):
            # Some firewalls pad octets with zeros, which ipaddress refuses.
            octets = [int(octet) for octet in match[0].split(joint)]
            if max(octets) > 255:
                continue
            address = ipaddress.IPv4Address(bytes(octets))
            if not _is_kept(address):
                yield *match.span(), address, joint


def _is_kept(address: ipaddress.IPv4Address) -> bool:
    return any(address in network for network in _KEPT_V4)


def _embedded_v4(address: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    if any(address in network for network in _MAPPED_V6):
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    return None


def _ipv6_matches(text: str) -> Iterator[tuple[int, int, ipaddress.IPv6Address]]:
    for match in _IPV6_RUN.finditer(text):
        found = _ipv6_in_run(text, match)
        if found:
            yield found


def _ipv6_in_run(text: str, match: re.Match[str]) -> tuple[int, int, ipaddress.IPv6Address] | None:
    """The address in a run of colon-separated groups.

    A label may be glued to its front ("src:2600::1") and a port to its end.
    """
    run = match[0]
    colons = [i for i, char in enumerate(run) if char == ":"]
    ends = sorted({len(run), *colons, *(i + 1 for i in colons)}, reverse=True)
    for start in [0, *(i + 1 for i in colons)]:
        for end in ends:
            if end - start < 3 or not _IPV6_END.match(text, match.start() + end):
                continue
            try:
                address = ipaddress.IPv6Address(run[start:end])
            except ValueError:
                continue
            embedded = _embedded_v4(address)
            if any(address in n for n in _REPLACED_V6) and not (embedded and _is_kept(embedded)):
                return match.start() + start, match.start() + end, address
    return None


def _hex_digits(text: str) -> str:
    return re.sub(r"[^0-9a-f]", "", text.lower())


def _mac_matches(text: str) -> Iterator[tuple[int, int, str]]:
    """MAC and EUI-64 addresses, except unset, broadcast and multicast ones."""
    for match in _MAC_DOTTED.finditer(text):
        yield from _identifying_macs(match.start(), match[0], (len(match[0]),))
    for match in _MAC_RUN.finditer(text):
        # netfilter logs destination, source and type as one run of 14 pairs.
        # Longer runs are certificate fingerprints.
        lengths = {17: (17,), 23: (23,), 35: (17, 17), 41: (17, 17)}.get(len(match[0]), ())
        if len(match[0]) == 20:  # a number in front, as in "vlan 22:08:00:27:4e:66:a1"
            yield from _identifying_macs(match.start() + 3, match[0][3:], (17,))
        yield from _identifying_macs(match.start(), match[0], lengths)


def _identifying_macs(
    offset: int, run: str, lengths: tuple[int, ...]
) -> Iterator[tuple[int, int, str]]:
    start = 0
    for length in lengths:
        mac = run[start : start + length]
        digits = _hex_digits(mac)
        if set(digits) not in ({"0"}, {"f"}) and not digits.startswith(("01005e", "3333")):
            yield offset + start, offset + start + length, mac
        start += length + 1
