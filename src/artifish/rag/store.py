"""Vector stores behind one interface.

Whatever a backend returns natively (a distance, or a similarity rescaled to
0..1), :meth:`VectorStore.query` reports cosine similarity in [-1, 1], so a
threshold means the same thing everywhere.

Each collection records the embedding model that filled it. Vectors from two
models can have the same length and still be unrelated, and a search across
them returns plausible nonsense, so opening a collection with another model is
an error.
"""

from __future__ import annotations

import math
import ssl
import threading
import uuid
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from operator import mul
from pathlib import Path
from typing import Any, Protocol

from artifish.config import CassandraSettings, Settings
from artifish.deps import require
from artifish.errors import ArtifishError, ConfigError, EndpointError
from artifish.rag.chunk import Chunk
from artifish.rag.embed import Vector
from artifish.rag.lock import ProcessLock

#: Cassandra refuses larger limits for a vector search.
MAX_RESULTS = 1000


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    source: str
    text: str
    score: float


@dataclass(frozen=True)
class IndexSpec:
    """What a collection must have been built with."""

    embedding_model: str
    dimension: int


@dataclass(frozen=True)
class StoreInfo:
    backend: str
    location: str
    collection: str
    embedding_model: str
    dimension: int
    #: Random per collection. The ingest manifest is tied to it, so a deleted
    #: and recreated collection is never mistaken for an up-to-date one.
    index_id: str


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None: ...

    def delete_source(self, source: str, *, keep: Collection[str] = ()) -> None:
        """Delete every chunk of ``source`` whose id is not in ``keep``."""
        ...

    def query(self, vector: Vector, k: int) -> list[Hit]:
        """The nearest chunks, best first, scored by cosine similarity."""
        ...

    def count(self) -> int: ...

    def info(self) -> StoreInfo: ...

    def close(self) -> None: ...


def open_store(
    settings: Settings, *, spec: IndexSpec | None = None, create: bool = False
) -> VectorStore:
    """Open the configured collection.

    With ``create`` a missing collection is created for ``spec``; otherwise it
    is an error, so that a typo in a name does not look like an empty index.
    Without ``spec`` the embedding model is not checked.
    """
    if create and spec is None:
        raise ValueError("creating a collection needs a spec")
    rag = settings.rag
    if rag.store == "chroma":
        return ChromaStore(rag.chroma_path, rag.collection, spec=spec, create=create)
    if rag.store == "cassandra":
        return CassandraStore(settings.cassandra, rag.collection, spec=spec, create=create)
    if spec is None:
        raise ConfigError("rag.store 'memory' keeps nothing between commands")
    return MemoryStore(spec, rag.collection)


def drop_collection(settings: Settings) -> str | None:
    """Delete the configured collection and return its index id, if it existed."""
    try:
        store = open_store(settings)
    except CollectionMissingError:
        return None
    try:
        index_id = store.info().index_id
        if isinstance(store, (ChromaStore, CassandraStore)):
            store.drop()
        return index_id
    finally:
        store.close()


class CollectionMissingError(ConfigError):
    def __init__(self, collection: str, location: str) -> None:
        super().__init__(
            f"no collection '{collection}' in {location}; run 'artifish rag ingest' first"
        )


def _check_spec(info: StoreInfo, spec: IndexSpec | None) -> None:
    if spec is None or spec == IndexSpec(info.embedding_model, info.dimension):
        return
    raise ConfigError(
        f"collection '{info.collection}' was built with {info.embedding_model} "
        f"({info.dimension} dimensions), but rag.embedding_model is {spec.embedding_model} "
        f"({spec.dimension}). Their vectors cannot be compared. Re-index with 'artifish rag "
        "ingest --rebuild', or set rag.collection to a new name"
    )


def _check_vectors(vectors: Iterable[Vector], dimension: int) -> None:
    for vector in vectors:
        if len(vector) != dimension:
            raise EndpointError(
                f"expected vectors of {dimension} dimensions, got {len(vector)}; re-index with "
                "'artifish rag ingest --rebuild'"
            )
        if not all(map(math.isfinite, vector)) or not any(vector):
            raise EndpointError("the embedding model produced a zero or non-finite vector")


@contextmanager
def _reported(backend: str) -> Iterator[None]:
    """Turn a driver's exceptions into one the CLI and the chat can show."""
    try:
        yield
    except ArtifishError:
        raise
    except Exception as exc:
        raise EndpointError(f"{backend} failed: {type(exc).__name__}: {exc}") from exc


def _batches(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# --- memory -----------------------------------------------------------------


class MemoryStore:
    """Exact search over a dictionary, for tests and small collections."""

    def __init__(self, spec: IndexSpec, collection: str = "memory") -> None:
        self._info = StoreInfo(
            "memory", "this process", collection, spec.embedding_model, spec.dimension, _new_id()
        )
        self._rows: dict[str, tuple[Chunk, Vector]] = {}
        self._lock = threading.Lock()

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        _check_vectors(vectors, self._info.dimension)
        rows = {c.id: (c, _unit(v)) for c, v in zip(chunks, vectors, strict=True)}
        with self._lock:
            self._rows.update(rows)

    def delete_source(self, source: str, *, keep: Collection[str] = ()) -> None:
        kept = set(keep)
        with self._lock:
            self._rows = {
                key: row
                for key, row in self._rows.items()
                if row[0].source != source or key in kept
            }

    def query(self, vector: Vector, k: int) -> list[Hit]:
        _check_vectors([vector], self._info.dimension)
        unit = _unit(vector)
        with self._lock:
            rows = list(self._rows.values())
        hits = [Hit(c.id, c.source, c.text, sum(map(mul, unit, v))) for c, v in rows]
        return sorted(hits, key=lambda hit: -hit.score)[:k]

    def count(self) -> int:
        return len(self._rows)

    def info(self) -> StoreInfo:
        return self._info

    def close(self) -> None:
        """Nothing to release."""


def _unit(vector: Vector) -> Vector:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


def _new_id() -> str:
    return uuid.uuid4().hex


# --- Chroma -----------------------------------------------------------------

_CHROMA_LOCK_TIMEOUT_S = 120.0


class ChromaStore:
    """A Chroma database in a local directory.

    Chroma expects to be the only process using its files, but a chat server
    has to survive an ingest. Two things make that safe. Every operation runs
    under a lock between processes, because reading the index while another
    process writes it crashes the interpreter. And the files are reopened when
    another process changed them, because an open client otherwise keeps
    finding deleted chunks and never finds new ones.
    """

    def __init__(
        self,
        path: Path,
        collection: str,
        *,
        spec: IndexSpec | None = None,
        create: bool = False,
    ) -> None:
        self._chromadb = require("chromadb", extra="rag")
        if not create and not path.is_dir():
            # The client would create an empty database at a mistyped path.
            raise CollectionMissingError(collection, str(path))
        self._path = path
        self._collection = collection
        self._spec = spec
        self._client: Any = None
        self._seen = 0
        self._closed = False
        self._lock = ProcessLock(path / "artifish.lock", timeout_s=_CHROMA_LOCK_TIMEOUT_S)
        try:
            with self._exclusive():
                self._open(create=create)
        except BaseException:
            self._lock.close()
            raise

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        with _reported("Chroma"), self._lock.held():
            yield

    def _open(self, *, create: bool = False) -> None:
        """(Re)open the files. Leaves nothing open when it fails."""
        config = require("chromadb.config", extra="rag")
        self._release()
        try:
            self._client = self._chromadb.PersistentClient(
                path=str(self._path), settings=config.Settings(anonymized_telemetry=False)
            )
            self._batch = self._client.get_max_batch_size()
            self._rows = self._find(create=create)
            self._info = _chroma_info(self._rows, str(self._path))
            _check_spec(self._info, self._spec)
            # Last, because opening touches the files.
            self._seen = self._modified()
        except BaseException:
            self._release()
            raise

    def _refresh(self) -> None:
        """Reopen if another process wrote, or if the last attempt to open failed."""
        if self._client is None or self._modified() != self._seen:
            self._open()

    def _release(self) -> None:
        client, self._client = self._client, None
        # Older supported releases have no close().
        getattr(client, "close", lambda: None)()

    def _find(self, *, create: bool) -> Any:
        errors = require("chromadb.errors", extra="rag")
        try:
            return self._client.get_collection(self._collection, embedding_function=None)
        except errors.NotFoundError:
            if not create or self._spec is None:
                raise CollectionMissingError(self._collection, str(self._path)) from None
        return self._client.create_collection(
            self._collection,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={
                "embedding_model": self._spec.embedding_model,
                "dimension": self._spec.dimension,
                "index_id": _new_id(),
            },
        )

    def _modified(self) -> int:
        """When the database, or its write-ahead log, last changed."""
        files = self._path.glob("chroma.sqlite3*")
        return max((file.stat().st_mtime_ns for file in files), default=0)

    @contextmanager
    def _changing(self) -> Iterator[None]:
        """For our own writes, which the open client does see."""
        with self._exclusive():
            self._refresh()
            yield
            self._seen = self._modified()

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        _check_vectors(vectors, self._info.dimension)
        with self._changing():
            for batch in _batches(list(zip(chunks, vectors, strict=True)), self._batch):
                self._rows.upsert(
                    ids=[chunk.id for chunk, _ in batch],
                    embeddings=[vector for _, vector in batch],
                    documents=[chunk.text for chunk, _ in batch],
                    metadatas=[
                        {"source": chunk.source, "ordinal": chunk.ordinal} for chunk, _ in batch
                    ],
                )

    def delete_source(self, source: str, *, keep: Collection[str] = ()) -> None:
        kept = set(keep)
        with self._changing():
            found = self._rows.get(where={"source": source}, include=[])["ids"]
            for batch in _batches([key for key in found if key not in kept], self._batch):
                self._rows.delete(ids=list(batch))

    def query(self, vector: Vector, k: int) -> list[Hit]:
        with self._exclusive():
            self._refresh()
            _check_vectors([vector], self._info.dimension)
            result = self._rows.query(
                query_embeddings=[vector],
                n_results=min(k, MAX_RESULTS),
                include=["documents", "metadatas", "distances"],
            )
        rows = zip(
            result["ids"][0],
            result["metadatas"][0],
            result["documents"][0],
            result["distances"][0],
            strict=True,
        )
        # In cosine space Chroma returns 1 - cos.
        return [Hit(key, str(meta["source"]), text, 1.0 - dist) for key, meta, text, dist in rows]

    def count(self) -> int:
        with self._exclusive():
            self._refresh()
            return int(self._rows.count())

    def info(self) -> StoreInfo:
        return self._info

    def drop(self) -> None:
        with self._changing():
            self._client.delete_collection(self._collection)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._exclusive():
            self._release()
        self._lock.close()


def _chroma_info(collection: Any, location: str) -> StoreInfo:
    metadata = collection.metadata or {}
    try:
        return StoreInfo(
            "chroma",
            location,
            collection.name,
            str(metadata["embedding_model"]),
            int(metadata["dimension"]),
            str(metadata["index_id"]),
        )
    except KeyError:
        raise ConfigError(
            f"collection '{collection.name}' in {location} was not created by this version of "
            "ArtiFish; set rag.collection to a new name"
        ) from None


# --- Cassandra --------------------------------------------------------------

_CATALOG = "artifish_collections"
_ROWS_PER_WRITE = 16
_CONNECT_TIMEOUT_S = 15.0
_REQUEST_TIMEOUT_S = 30.0


class CassandraStore:
    """A table with an SAI vector index. Needs Cassandra 5.0 or later.

    Rows are partitioned by source, which makes replacing or deleting a
    document one cheap operation on one partition.
    """

    def __init__(
        self,
        settings: CassandraSettings,
        collection: str,
        *,
        spec: IndexSpec | None = None,
        create: bool = False,
    ) -> None:
        # Quoted so that a reserved word works, lower-cased so that the quoted
        # name matches what an unquoted one in cqlsh refers to.
        self._keyspace = settings.keyspace.lower()
        self._collection = collection.lower()
        self._table = f'"{self._keyspace}"."{self._collection}"'
        self._catalog = f'"{self._keyspace}".{_CATALOG}'
        self._location = f"{','.join(settings.hosts)}:{settings.port}/{self._keyspace}"
        self._cluster = _cassandra_cluster(settings)
        try:
            with _reported("Cassandra"):
                self._session = _cassandra_connect(self._cluster, self._location)
                _check_cassandra_version(self._session)
                info = self._lookup()
                if info is None:
                    if not create or spec is None:
                        raise CollectionMissingError(collection, self._location)
                    info = self._create(spec, settings.replication)
                self._info = info
                _check_spec(info, spec)
                self._prepare()
        except BaseException:
            # A Cluster owns threads and sockets that outlive a failed connect.
            self._cluster.shutdown()
            raise

    # -- schema --

    def _exists(self, kind: str, **where: str) -> bool:
        clause = " AND ".join(f"{column} = %s" for column in where)
        rows = self._session.execute(
            f"SELECT * FROM system_schema.{kind} WHERE {clause}",  # noqa: S608 - fixed names
            tuple(where.values()),
        )
        return rows.one() is not None

    def _lookup(self) -> StoreInfo | None:
        if not self._exists("tables", keyspace_name=self._keyspace, table_name=_CATALOG):
            return None
        row = self._session.execute(
            f"SELECT embedding_model, dimension, index_id FROM {self._catalog} "  # noqa: S608
            "WHERE name = %s",
            (self._collection,),
        ).one()
        if row is None or not self._exists(
            "tables", keyspace_name=self._keyspace, table_name=self._collection
        ):
            return None
        return self._describe(IndexSpec(row.embedding_model, row.dimension), row.index_id)

    def _describe(self, spec: IndexSpec, index_id: str) -> StoreInfo:
        return StoreInfo(
            "cassandra",
            self._location,
            self._collection,
            spec.embedding_model,
            spec.dimension,
            index_id,
        )

    def _create(self, spec: IndexSpec, replication: dict[str, str | int]) -> StoreInfo:
        """Create whatever is missing.

        The catalog row is written last: its presence means that the table and
        the index are complete, so an interrupted run is simply repeated.
        """
        run = self._session.execute
        if not self._exists("keyspaces", keyspace_name=self._keyspace):
            run(
                f'CREATE KEYSPACE IF NOT EXISTS "{self._keyspace}" '
                f"WITH replication = {_replication_literal(replication)}"
            )
        run(
            f"CREATE TABLE IF NOT EXISTS {self._catalog} (name text PRIMARY KEY, "
            "embedding_model text, dimension int, index_id text)"
        )
        self._forget_dropped_table()
        run(
            f"CREATE TABLE IF NOT EXISTS {self._table} (source text, chunk_id text, "
            f"ordinal int, body text, embedding vector<float, {spec.dimension}>, "
            "PRIMARY KEY ((source), chunk_id))"
        )
        self._check_column(spec)
        run(
            f'CREATE INDEX IF NOT EXISTS "{self._collection}_ann" ON {self._table} (embedding) '
            "USING 'sai' WITH OPTIONS = {'similarity_function': 'cosine'}"
        )
        run(
            f"INSERT INTO {self._catalog} (name, embedding_model, dimension, index_id) "  # noqa: S608
            "VALUES (%s, %s, %s, %s) IF NOT EXISTS",
            (self._collection, spec.embedding_model, spec.dimension, _new_id()),
        )
        info = self._lookup()
        if info is None:
            raise EndpointError("Cassandra did not store the collection's description")
        return info

    def _forget_dropped_table(self) -> None:
        """Delete a description whose table was dropped by hand.

        Keeping it would give the new, empty table the old index id, and the
        ingest manifest would take every document for indexed.
        """
        row = self._session.execute(
            f"SELECT index_id FROM {self._catalog} WHERE name = %s",  # noqa: S608
            (self._collection,),
        ).one()
        # In this order, and only for the id just read: another process may be
        # creating the same collection, and its description must stay.
        if row is None or self._exists(
            "tables", keyspace_name=self._keyspace, table_name=self._collection
        ):
            return
        self._session.execute(
            f"DELETE FROM {self._catalog} WHERE name = %s IF index_id = %s",  # noqa: S608
            (self._collection, row.index_id),
        )

    def _check_column(self, spec: IndexSpec) -> None:
        """Catch a table left by an interrupted run or made by another program."""
        row = self._session.execute(
            "SELECT type FROM system_schema.columns WHERE keyspace_name = %s "
            "AND table_name = %s AND column_name = 'embedding'",
            (self._keyspace, self._collection),
        ).one()
        if row is None or row.type.replace(" ", "") != f"vector<float,{spec.dimension}>":
            raise ConfigError(
                f"table {self._table} already exists with another layout; drop it or set "
                "rag.collection to a new name"
            )

    # -- data --

    def _prepare(self) -> None:
        level = require("cassandra", extra="cassandra").ConsistencyLevel
        prepare = self._session.prepare
        self._insert = prepare(
            f"INSERT INTO {self._table} (source, chunk_id, ordinal, body, embedding) "  # noqa: S608
            "VALUES (?, ?, ?, ?, ?)"
        )
        self._ids = prepare(f"SELECT chunk_id FROM {self._table} WHERE source = ?")  # noqa: S608
        self._delete = prepare(
            f"DELETE FROM {self._table} WHERE source = ? AND chunk_id = ?"  # noqa: S608
        )
        self._search = prepare(
            "SELECT source, chunk_id, body, similarity_cosine(embedding, ?) AS score "  # noqa: S608
            f"FROM {self._table} ORDER BY embedding ANN OF ? LIMIT ?"
        )
        # Cassandra serves vector searches at this level only; asking for more
        # is downgraded with a warning on every query.
        self._search.consistency_level = level.LOCAL_ONE

    def _write(self, statement: Any, rows: Iterable[tuple[Any, ...]]) -> None:
        """Run ``statement`` for rows whose first value is the source.

        A batch within one partition is a single mutation. Sending the rows
        concurrently instead is what the driver suggests, but the vector index
        accepts only about as many insertions at once as the server has
        processor cores and fails the write beyond that.
        """
        query = require("cassandra.query", extra="cassandra")
        by_source: dict[str, list[tuple[Any, ...]]] = {}
        for row in rows:
            by_source.setdefault(row[0], []).append(row)
        for group in by_source.values():
            for part in _batches(group, _ROWS_PER_WRITE):
                batch = query.BatchStatement(batch_type=query.BatchType.UNLOGGED)
                for row in part:
                    batch.add(statement, row)
                self._session.execute(batch)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        _check_vectors(vectors, self._info.dimension)
        rows = [
            (c.source, c.id, c.ordinal, c.text, v) for c, v in zip(chunks, vectors, strict=True)
        ]
        with _reported("Cassandra"):
            self._write(self._insert, rows)

    def delete_source(self, source: str, *, keep: Collection[str] = ()) -> None:
        kept = set(keep)
        with _reported("Cassandra"):
            found = [row.chunk_id for row in self._session.execute(self._ids, (source,))]
            self._write(self._delete, [(source, key) for key in found if key not in kept])

    def query(self, vector: Vector, k: int) -> list[Hit]:
        _check_vectors([vector], self._info.dimension)
        with _reported("Cassandra"):
            rows = list(self._session.execute(self._search, (vector, vector, min(k, MAX_RESULTS))))
        # similarity_cosine() returns (1 + cos) / 2.
        return [Hit(r.chunk_id, r.source, r.body, 2.0 * r.score - 1.0) for r in rows]

    def count(self) -> int:
        with _reported("Cassandra"):
            row = self._session.execute(f"SELECT COUNT(*) AS n FROM {self._table}").one()  # noqa: S608
        return int(row.n)

    def info(self) -> StoreInfo:
        return self._info

    def drop(self) -> None:
        with _reported("Cassandra"):
            # The description goes first: without it the collection counts as
            # absent, so an interruption here cannot leave a half-dropped one.
            self._session.execute(
                f"DELETE FROM {self._catalog} WHERE name = %s IF EXISTS",  # noqa: S608
                (self._collection,),
            )
            self._session.execute(f"DROP TABLE IF EXISTS {self._table}")

    def close(self) -> None:
        self._cluster.shutdown()


def _cassandra_cluster(settings: CassandraSettings) -> Any:
    driver = require("cassandra", extra="cassandra")
    cluster = require("cassandra.cluster", extra="cassandra")
    policies = require("cassandra.policies", extra="cassandra")
    auth = None
    if settings.username or settings.password:
        if not (settings.username and settings.password):
            raise ConfigError("set both cassandra.username and cassandra.password, or neither")
        auth = require("cassandra.auth", extra="cassandra").PlainTextAuthProvider(
            settings.username, settings.password.get_secret_value()
        )
    profile = cluster.ExecutionProfile(
        load_balancing_policy=policies.TokenAwarePolicy(policies.DCAwareRoundRobinPolicy()),
        consistency_level=driver.ConsistencyLevel.LOCAL_QUORUM,
        request_timeout=_REQUEST_TIMEOUT_S,
    )
    return cluster.Cluster(
        settings.hosts,
        port=settings.port,
        auth_provider=auth,
        ssl_context=_tls_context(settings),
        protocol_version=driver.ProtocolVersion.V5,
        execution_profiles={cluster.EXEC_PROFILE_DEFAULT: profile},
        connect_timeout=_CONNECT_TIMEOUT_S,
        control_connection_timeout=_CONNECT_TIMEOUT_S,
        # The default policy stops for good after 64 attempts, which leaves a
        # long-running chat server broken after the database is back.
        reconnection_policy=policies.ExponentialReconnectionPolicy(1.0, 60.0, max_attempts=None),
    )


def _tls_context(settings: CassandraSettings) -> ssl.SSLContext | None:
    if not settings.ssl:
        if settings.ca_cert:
            raise ConfigError("cassandra.ca_cert is set but cassandra.ssl is not")
        return None
    try:
        # The default context verifies the certificate and its name. The driver
        # connects to resolved addresses, so certificates must list the nodes'
        # IP addresses.
        return ssl.create_default_context(cafile=settings.ca_cert)
    except OSError as exc:
        raise ConfigError(f"cannot read cassandra.ca_cert {settings.ca_cert}: {exc}") from exc


def _cassandra_connect(cluster: Any, location: str) -> Any:
    no_host = require("cassandra.cluster", extra="cassandra").NoHostAvailable
    try:
        return cluster.connect()
    except no_host as exc:
        reasons = {f"{type(e).__name__}: {e}" for e in getattr(exc, "errors", {}).values()}
        raise EndpointError(
            f"cannot connect to Cassandra at {location} ({'; '.join(sorted(reasons)) or exc}). "
            "Check cassandra.hosts, port and credentials; version 5.0 or later is required"
        ) from exc


def _check_cassandra_version(session: Any) -> None:
    version = str(session.execute("SELECT release_version FROM system.local").one().release_version)
    if int(version.split(".", maxsplit=1)[0]) < 5:
        raise ConfigError(
            f"Cassandra {version} has no vector search; version 5.0 or later is required. "
            "Upgrade it, or set rag.store to chroma"
        )


def _replication_literal(replication: dict[str, str | int]) -> str:
    """A CQL map literal. DDL takes no bound parameters, so quote by hand."""

    def quote(value: str | int) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    return "{" + ", ".join(f"{quote(k)}: {quote(v)}" for k, v in replication.items()) + "}"
