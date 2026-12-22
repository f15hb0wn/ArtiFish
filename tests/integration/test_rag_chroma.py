"""The Chroma store, and the commands on top of it."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from typer.testing import CliRunner

pytest.importorskip("chromadb")

from artifish.cli import app
from artifish.errors import ConfigError, EndpointError
from artifish.rag.store import ChromaStore
from unit.test_rag_store import SPEC, PersistentStoreContract, chunk

pytestmark = pytest.mark.integration


class TestChromaStore(PersistentStoreContract):
    @pytest.fixture
    def open(self, tmp_path):
        return lambda spec, create=True: ChromaStore(
            tmp_path / "db", "documents", spec=spec, create=create
        )


def test_searching_a_mistyped_path_does_not_create_a_database(tmp_path):
    with pytest.raises(ConfigError, match="no collection"):
        ChromaStore(tmp_path / "typo", "documents", spec=SPEC)
    assert list(tmp_path.iterdir()) == []


def test_foreign_collection_is_not_adopted(tmp_path):
    import chromadb

    with chromadb.PersistentClient(path=str(tmp_path)) as client:
        client.create_collection("documents")
    with pytest.raises(ConfigError, match="new name"):
        ChromaStore(tmp_path, "documents", spec=SPEC, create=True)


_OTHER_PROCESS = """
import sys
from pathlib import Path
from artifish.rag.chunk import Chunk
from artifish.rag.store import ChromaStore, IndexSpec
store = ChromaStore(Path(sys.argv[1]), "documents", spec=IndexSpec("model-a", 3), create=True)
chunks = [Chunk(f"n{i}", "new", i, "new") for i in range(20)]
store.upsert(chunks, [[0.0, 1.0, i / 99] for i in range(20)])
store.delete_source("old")
store.close()
"""


def test_an_open_store_sees_what_another_process_wrote(tmp_path):
    store = ChromaStore(tmp_path, "documents", spec=SPEC, create=True)
    store.upsert(
        [chunk("old", i, "old") for i in range(20)], [[1.0, 0.0, i / 99] for i in range(20)]
    )
    assert store.query([1.0, 0.0, 0.0], 1)[0].source == "old"
    subprocess.run([sys.executable, "-c", _OTHER_PROCESS, str(tmp_path)], check=True, timeout=60)
    assert {hit.source for hit in store.query([1.0, 1.0, 0.0], 40)} == {"new"}
    opened = store._client
    store.query([1.0, 1.0, 0.0], 40)
    assert store._client is opened, "searching alone must not reopen the files"
    store.close()


_BUSY = """
import sys
from pathlib import Path
from artifish.rag.chunk import Chunk
from artifish.rag.store import ChromaStore, IndexSpec
store = ChromaStore(Path(sys.argv[1]), "documents", spec=IndexSpec("model-a", 3), create=True)
for round in range(40):
    if sys.argv[2] == "read":
        assert all(hit.text for hit in store.query([1.0, 1.0, 0.0], 50))
        continue
    chunks = [Chunk(f"{round}-{i}", f"file {i % 5}", i, "text") for i in range(200)]
    store.upsert(chunks, [[1.0, float(round), i / 99] for i in range(200)])
    store.delete_source("file 1")
store.close()
"""


def test_searching_while_another_process_writes(tmp_path):
    """Without the lock between processes this fails, at times with a segmentation fault."""
    ChromaStore(tmp_path, "documents", spec=SPEC, create=True).close()
    command = [sys.executable, "-c", _BUSY, str(tmp_path)]
    running = [subprocess.Popen([*command, role]) for role in ("write", "read", "read")]
    assert [process.wait(timeout=100) for process in running] == [0, 0, 0]


def test_closing_twice_is_harmless(tmp_path):
    store = ChromaStore(tmp_path, "documents", spec=SPEC, create=True)
    store.close()
    store.close()
    with pytest.raises(EndpointError):
        store.query([1.0, 0.0, 0.0], 1)


def test_a_store_dropped_by_another_process_recovers(tmp_path):
    store = ChromaStore(tmp_path, "documents", spec=SPEC, create=True)
    store.drop()
    store._seen = 0
    for _ in range(2):
        with pytest.raises(ConfigError, match="no collection"):
            store.query([1.0, 0.0, 0.0], 1)
    ChromaStore(tmp_path, "documents", spec=SPEC, create=True).close()
    assert store.query([1.0, 0.0, 0.0], 1) == []
    store.close()


@pytest.fixture
def project(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "vpn.md").write_text("# VPN\n\nReset the vpn token.")
    (docs / "print.md").write_text("Printer jams.")

    def run(*args, **rag):
        values = {
            "data_dir": str(docs),
            "state_dir": str(tmp_path / "state"),
            "chroma_path": str(tmp_path / "state" / "chroma"),
            "embedding_model": "hashing",
            "reranker_model": "lexical",
            "min_similarity": 0.05,
            **rag,
        }
        config = tmp_path / "settings.yaml"
        config.write_text(json.dumps({"rag": values}))
        return CliRunner().invoke(app, ["-c", str(config), "rag", *args])

    run.docs = docs
    return run


def test_ingest_query_status_and_prune(project):
    assert "run 'artifish rag ingest'" in str(project("query", "vpn").exception)

    result = project("ingest")
    assert result.exit_code == 0, result.output
    assert "2 added" in result.stdout
    found = json.loads(project("query", "vpn token", "--json").stdout)
    assert [row["source"] for row in found] == ["vpn.md"]

    (project.docs / "vpn.md").unlink()
    (project.docs / "bad.json").write_text("{")
    result = project("ingest", "--json")
    assert result.exit_code == 3, "a file that failed must fail the command"
    report = json.loads(result.stdout)
    assert (report["removed"], list(report["failed"])) == (["vpn.md"], ["bad.json"])
    assert json.loads(project("query", "vpn token", "--json").stdout) == []

    status = json.loads(project("status", "--json").stdout)
    assert status["chunks"] == 1
    assert status["files"] == {"indexed": 1, "failed": 1}
    assert "bad.json" in project("status").output


def test_rebuild_after_changing_the_embedding_model(project, monkeypatch):
    from artifish.rag.embed import HashingEmbedder

    project("ingest")
    monkeypatch.setattr(HashingEmbedder, "dimension", 64)
    assert "--rebuild" in str(project("ingest").exception)
    result = project("ingest", "--rebuild")
    assert "2 added" in result.output
    assert json.loads(project("query", "vpn token", "--json").stdout)


def test_rebuild_refuses_an_empty_directory(project):
    project("ingest")
    for path in project.docs.iterdir():
        path.unlink()
    assert isinstance(project("ingest", "--rebuild").exception, ConfigError)
    assert json.loads(project("status", "--json").stdout)["chunks"] == 2
