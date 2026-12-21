"""The Cassandra store against a real server in a container."""

from __future__ import annotations

import shutil
import ssl
import subprocess
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("cassandra")

from artifish.config import CassandraSettings
from artifish.errors import ConfigError, EndpointError
from artifish.rag import store as store_module
from artifish.rag.store import CassandraStore, IndexSpec
from unit.test_rag_store import SPEC, PersistentStoreContract, chunk

IMAGE = "cassandra:5"
START_TIMEOUT_S = 180


def docker(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


@pytest.fixture(scope="module")
def server():
    if shutil.which("docker") is None or docker("info").returncode:
        pytest.skip("needs a Docker daemon")
    if docker("image", "inspect", IMAGE).returncode:
        pulled = docker("pull", "--quiet", IMAGE, timeout=600)
        if pulled.returncode:
            pytest.skip(f"cannot pull {IMAGE}: {pulled.stderr.strip()}")
    heap = ["-e", "MAX_HEAP_SIZE=512M", "-e", "HEAP_NEWSIZE=128M"]
    started = docker("run", "--rm", "-d", "-p", "127.0.0.1::9042", *heap, IMAGE)
    assert started.returncode == 0, started.stderr
    container = started.stdout.strip()
    try:
        port = int(docker("port", container, "9042/tcp").stdout.split(":")[-1])
        settings = CassandraSettings(hosts=["127.0.0.1"], port=port, keyspace="Order")
        deadline = time.monotonic() + START_TIMEOUT_S
        while "Starting listening for CQL clients" not in docker("logs", container).stdout:
            assert time.monotonic() < deadline, docker("logs", "--tail", "20", container).stdout
            time.sleep(1)
        yield settings
    finally:
        docker("rm", "-f", "-v", container)


pytestmark = [pytest.mark.integration, pytest.mark.docker]


class TestCassandraStore(PersistentStoreContract):
    @pytest.fixture
    def open(self, server, request):
        # A name per test, because the server is shared by all of them.
        name = f"t{abs(hash(request.node.name))}"
        return lambda spec, create=True: CassandraStore(server, name, spec=spec, create=create)


def test_interrupted_creation_is_completed(server):
    store = CassandraStore(server, "partial", spec=SPEC, create=True)
    store._session.execute(f"DELETE FROM {store._catalog} WHERE name = 'partial' IF EXISTS")
    store._session.execute('DROP INDEX "order"."partial_ann"')
    store.close()
    with pytest.raises(ConfigError, match="no collection"):
        CassandraStore(server, "partial", spec=SPEC)
    with pytest.raises(ConfigError, match="another layout"):
        CassandraStore(server, "partial", spec=IndexSpec("m", 7), create=True)
    store = CassandraStore(server, "partial", spec=SPEC, create=True)
    store.upsert([chunk("a", 0, "x")], [[1.0, 0.0, 0.0]])
    assert len(store.query([1.0, 0.0, 0.0], 1)) == 1
    store.close()


def test_many_chunks_are_written_replaced_and_found(server):
    store = CassandraStore(server, "many", spec=SPEC, create=True)
    chunks = [chunk("a", i, f"text {i}") for i in range(6000)]
    store.upsert(chunks, [[1.0, i / 1000, 0.5] for i in range(6000)])
    assert store.count() == 6000
    assert store.query([1.0, 0.0, 0.5], 1)[0].text == "text 0"
    store.delete_source("a", keep=[c.id for c in chunks[:10]])
    assert store.count() == 10
    store.close()


def test_old_servers_are_refused_and_released(server, monkeypatch):
    made = []
    real = store_module._cassandra_cluster

    def remember(settings):
        made.append(real(settings))
        return made[-1]

    def too_old(_session):
        raise ConfigError("version 5.0 or later is required")

    monkeypatch.setattr(store_module, "_cassandra_cluster", remember)
    monkeypatch.setattr(store_module, "_check_cassandra_version", too_old)
    with pytest.raises(ConfigError, match=r"5\.0 or later"):
        CassandraStore(server, "never", spec=SPEC, create=True)
    assert made[0].is_shutdown


def test_reconnection_never_gives_up():
    cluster = store_module._cassandra_cluster(CassandraSettings())
    try:
        delays = cluster.reconnection_policy.new_schedule()
        assert max(next(delays) for _ in range(500)) <= 70
    finally:
        cluster.shutdown()


def test_unreachable_server_is_explained():
    settings = CassandraSettings(port=9, username="u", password="hunter2secret")
    with pytest.raises(EndpointError, match="cannot connect to Cassandra") as caught:
        CassandraStore(settings, "documents", spec=SPEC)
    assert "hunter2secret" not in str(caught.value)


def test_credentials_and_tls_settings(tmp_path):
    with pytest.raises(ConfigError, match=r"cassandra\.password"):
        store_module._cassandra_cluster(CassandraSettings(username="u"))
    with pytest.raises(ConfigError, match=r"cassandra\.ssl"):
        store_module._cassandra_cluster(CassandraSettings(ca_cert=tmp_path / "ca.pem"))
    with pytest.raises(ConfigError, match="ca_cert"):
        store_module._cassandra_cluster(CassandraSettings(ssl=True, ca_cert=tmp_path / "none"))
    context = store_module._tls_context(CassandraSettings(ssl=True))
    assert context is not None
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname


def test_version_check_and_replication_literal():
    def session(version):
        row = SimpleNamespace(release_version=version)
        return SimpleNamespace(execute=lambda _: SimpleNamespace(one=lambda: row))

    store_module._check_cassandra_version(session("5.0.2"))
    with pytest.raises(ConfigError, match=r"4\.1\.3"):
        store_module._check_cassandra_version(session("4.1.3"))
    literal = store_module._replication_literal({"class": "NetworkTopologyStrategy", "d'c": 3})
    assert literal == "{'class': 'NetworkTopologyStrategy', 'd''c': '3'}"
