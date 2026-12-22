"""Read log records from a WitFoo Precinct Cassandra cluster.

The rows hold a customer's real logs. They are handed over one at a time for
sanitising and are neither logged nor written to disk here.
"""

from __future__ import annotations

import socket
import ssl
from collections.abc import Iterator
from typing import Any

from artifish.config import CassandraSettings
from artifish.data.syslog import Record, unwrap
from artifish.deps import require
from artifish.errors import ConfigError, EndpointError

_QUERIES = (
    "SELECT object FROM precinct.incidents",
    "SELECT artifact_json FROM artifacts.artifacts",
)
#: Incidents can be megabytes each, so pages are small.
_PAGE_ROWS = 10


def tls_context(settings: CassandraSettings, *, insecure: bool = False) -> ssl.SSLContext:
    """TLS is always used: the login would otherwise cross the network in the clear."""
    try:
        context = ssl.create_default_context(
            cafile=str(settings.ca_cert) if settings.ca_cert else None
        )
    except (OSError, ssl.SSLError) as exc:
        raise ConfigError(f"cassandra.ca_cert: cannot load {settings.ca_cert} ({exc})") from None
    if insecure:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def fetch_records(settings: CassandraSettings, *, insecure_tls: bool = False) -> Iterator[Record]:
    """Yield the records of all incidents and then of all artifacts."""
    driver = require("cassandra.cluster", extra="cassandra")
    from cassandra import DriverException
    from cassandra.auth import PlainTextAuthProvider
    from cassandra.policies import WhiteListRoundRobinPolicy

    context = tls_context(settings, insecure=insecure_tls)
    auth = None
    if settings.username:
        password = settings.password.get_secret_value() if settings.password else ""
        auth = PlainTextAuthProvider(username=settings.username, password=password)
    cluster = None
    try:
        # Other nodes announce themselves by address, which certificates rarely
        # list, so only the configured hosts are queried.
        policy = WhiteListRoundRobinPolicy(settings.hosts)
        cluster = driver.Cluster(
            _endpoints(settings),
            port=settings.port,
            auth_provider=auth,
            ssl_context=context,
            execution_profiles={
                driver.EXEC_PROFILE_DEFAULT: driver.ExecutionProfile(load_balancing_policy=policy)
            },
        )
        yield from read_rows(cluster.connect())
    except (driver.NoHostAvailable, DriverException, OSError) as exc:
        raise EndpointError(
            f"cannot read from Cassandra at {', '.join(settings.hosts)} port {settings.port}: "
            f"{exc}. Check cassandra.hosts, username and password, and set cassandra.ca_cert if "
            "the cluster uses its own certificate authority"
        ) from exc
    finally:
        if cluster is not None:
            cluster.shutdown()


def _endpoints(settings: CassandraSettings) -> list[Any]:
    """The configured hosts, each remembering the name its certificate must show.

    Given plain names, the driver resolves them first and then checks the
    certificate against the bare address, which fails for almost every cluster.
    """
    from cassandra.connection import DefaultEndPoint

    class NamedEndPoint(DefaultEndPoint):  # type: ignore[misc]
        def __init__(self, address: str, port: int, name: str) -> None:
            super().__init__(address, port)
            self._name = name

        @property
        def ssl_options(self) -> dict[str, str]:
            return {"server_hostname": self._name}

    return [
        NamedEndPoint(str(info[4][0]), settings.port, host)
        for host in settings.hosts
        for info in socket.getaddrinfo(host, settings.port, type=socket.SOCK_STREAM)
    ]


def read_rows(session: Any) -> Iterator[Record]:
    from cassandra.query import SimpleStatement

    for query in _QUERIES:
        for row in session.execute(SimpleStatement(query, fetch_size=_PAGE_ROWS)):
            yield from unwrap(row._asdict())
