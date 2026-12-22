"""Keeping the index in step with a directory."""

from __future__ import annotations

import os

import pytest
from typer.testing import CliRunner

from artifish.errors import ConfigError, EndpointError
from artifish.rag import cli as rag_cli
from artifish.rag import extract as extract_module
from artifish.rag import ingest as ingest_module
from artifish.rag.embed import HashingEmbedder
from artifish.rag.extract import Document
from artifish.rag.ingest import Manifest, Report, ingest, scan_files
from artifish.rag.store import IndexSpec, MemoryStore


class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        self.texts = []
        self.largest = 0

    def embed_documents(self, texts):
        self.texts += texts
        self.largest = max(self.largest, len(texts))
        return super().embed_documents(texts)


class Corpus:
    def __init__(self, tmp_path):
        self.dir = tmp_path / "docs"
        self.dir.mkdir()
        self.embedder = CountingEmbedder()
        self.store = MemoryStore(IndexSpec("hashing", self.embedder.dimension))
        self.manifest = Manifest(tmp_path / "state" / "m.sqlite", self.store.info().index_id)

    def write(self, name, text):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def run(self, **options):
        self.embedder.texts.clear()
        options = {"chunk_chars": 200, "chunk_overlap": 0, **options}
        return ingest(self.dir, self.store, self.embedder, self.manifest, **options)

    def texts(self, source=None):
        hits = self.store.query([1.0] * self.embedder.dimension, 10_000)
        return sorted(h.text for h in hits if source in (None, h.source))


@pytest.fixture
def corpus(tmp_path):
    corpus = Corpus(tmp_path)
    yield corpus
    corpus.manifest.close()


def test_new_changed_unchanged_and_removed(corpus):
    corpus.write("a.txt", "alpha")
    corpus.write("sub/b.md", "beta")
    report = corpus.run()
    assert (report.added, report.chunks_written) == (["a.txt", "sub/b.md"], 2)

    report = corpus.run()
    assert report.unchanged == ["a.txt", "sub/b.md"]
    assert corpus.embedder.texts == []

    corpus.write("a.txt", "alpha two")
    (corpus.dir / "sub/b.md").unlink()
    report = corpus.run()
    assert (report.updated, report.removed) == (["a.txt"], ["sub/b.md"])
    assert corpus.texts() == ["alpha two"], "no stale chunk may survive"


def test_growing_file_embeds_only_what_is_new(corpus):
    lines = [f"event {i} " + "x" * 150 for i in range(5)]
    corpus.write("a.log", "\n".join(lines))
    corpus.run()
    corpus.write("a.log", "\n".join([*lines, "event 5 " + "y" * 150]))
    assert corpus.run().chunks_written == 1
    assert len(corpus.texts()) == 6


def test_settings_change_reindexes(corpus):
    corpus.write("a.txt", "one two three " * 40)
    corpus.run()
    before = len(corpus.texts())
    assert corpus.run(chunk_chars=400).updated == ["a.txt"]
    assert len(corpus.texts()) < before


def test_failure_is_recorded_and_retried(corpus):
    path = corpus.write("a.json", "{broken")
    corpus.write("b.txt", "fine")
    report = corpus.run()
    assert list(report.failed) == ["a.json"]
    assert report.added == ["b.txt"]
    assert corpus.manifest.records()["a.json"].error
    assert list(corpus.run().failed) == ["a.json"], "an unchanged broken file is tried again"
    path.write_text('{"now": "valid"}')
    assert corpus.run().updated == ["a.json"]
    assert corpus.manifest.records()["a.json"].error == ""


def test_document_that_breaks_keeps_its_last_good_version(corpus):
    corpus.write("a.json", '{"v": 1}')
    corpus.run()
    corpus.write("a.json", "{broken")
    assert corpus.run().failed
    assert corpus.texts() == ['{\n  "v": 1\n}']


@pytest.mark.parametrize("broken", ["upsert", "delete_source"])
def test_interrupted_update_never_loses_the_document(corpus, monkeypatch, broken):
    corpus.write("a.txt", "version one")
    corpus.run()
    corpus.write("a.txt", "version two")

    def fail(*_args, **_kwargs):
        raise EndpointError("store went away")

    with monkeypatch.context() as patch:
        patch.setattr(corpus.store, broken, fail)
        with pytest.raises(EndpointError):
            corpus.run()
        assert "version one" in corpus.texts()
    # Reverting the file must not be mistaken for "already stored".
    corpus.write("a.txt", "version one")
    assert corpus.run().updated == ["a.txt"]
    assert corpus.texts() == ["version one"]


def test_store_replaced_behind_our_back_is_filled_again(corpus):
    corpus.write("a.txt", "alpha")
    corpus.run()
    fresh = MemoryStore(IndexSpec("hashing", corpus.embedder.dimension))
    corpus.manifest._index_id = fresh.info().index_id
    corpus.store = fresh
    assert corpus.run().added == ["a.txt"]


def test_vanished_data_is_not_mistaken_for_deletion(corpus):
    path = corpus.write("a.txt", "alpha")
    corpus.run()
    path.unlink()
    with pytest.raises(ConfigError, match="--allow-empty"):
        corpus.run()
    corpus.write("other.txt", "from the wrong directory")
    with pytest.raises(ConfigError, match="--allow-empty"):
        corpus.run()
    assert corpus.texts() == ["alpha"]
    assert corpus.run(prune=False).missing == ["a.txt"]
    (corpus.dir / "other.txt").unlink()
    assert corpus.run(allow_empty=True).removed == ["a.txt", "other.txt"]
    assert corpus.texts() == []


def test_missing_directory_is_an_error(corpus, tmp_path):
    corpus.dir = tmp_path / "unmounted"
    with pytest.raises(ConfigError, match="not found"):
        corpus.run(allow_empty=True)


def test_unreadable_folder_does_not_prune_its_documents(corpus, monkeypatch):
    corpus.write("a.txt", "alpha")
    locked = corpus.write("locked/b.txt", "beta").parent
    corpus.run()
    real = os.scandir

    def scandir(path):
        if os.fspath(path) == str(locked):
            raise PermissionError(13, "Permission denied", str(locked))
        return real(path)

    monkeypatch.setattr(ingest_module.os, "scandir", scandir)
    report = corpus.run()
    assert report.failed == {"locked": "Permission denied"}
    assert report.removed == []
    assert corpus.texts("locked/b.txt") == ["beta"]


def test_links_out_of_the_directory_are_skipped(corpus, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    corpus.write("a.txt", "alpha")
    (corpus.dir / "link.txt").symlink_to(secret)
    (corpus.dir / "inside.txt").symlink_to(corpus.dir / "a.txt")
    report = corpus.run()
    assert report.skipped_links == ["link.txt"]
    assert report.added == ["a.txt", "inside.txt"]


def test_linked_folders_and_broken_links_are_reported(corpus, tmp_path):
    outside = tmp_path / "runbooks"
    outside.mkdir()
    (outside / "vpn.md").write_text("gamma")
    corpus.write("real/a.txt", "alpha")
    (corpus.dir / "real/linked").symlink_to(outside)
    (corpus.dir / "again").symlink_to(corpus.dir / "real")
    (corpus.dir / "loop").symlink_to(corpus.dir)
    (corpus.dir / ".hidden").symlink_to(outside)
    for name in ("broken.txt", "unmounted", "v1.2", "old.doc", ".gone"):
        (corpus.dir / name).symlink_to(tmp_path / "missing")
    (corpus.dir / "itself").symlink_to("itself")
    corpus.write("real/tool.bin", "x")
    (corpus.dir / "tool").symlink_to(corpus.dir / "real/tool.bin")
    report = corpus.run()
    assert report.skipped_links == [
        "again", "broken.txt", "itself", "loop", "old.doc", "real/linked", "unmounted", "v1.2",
    ]  # fmt: skip
    assert report.unsupported == {}
    assert report.added == ["real/a.txt"]


def test_skipped_links_are_named_on_the_command_line(tmp_path, monkeypatch):
    data = tmp_path / "docs"
    data.mkdir()
    (data / "a.txt").write_text("alpha")
    (data / "linked").symlink_to(tmp_path)
    report = Report(added=["a.txt"], skipped_links=scan_files(data).skipped_links)
    monkeypatch.setattr(rag_cli, "run_ingest", lambda *args, **kwargs: report)
    result = CliRunner().invoke(rag_cli.app, ["ingest"])
    assert "skipped: linked: " in result.output


def test_unsupported_hidden_and_lock_files(corpus):
    for name in ("old.doc", "x.bin", ".hidden.txt", "~$open.docx", ".git/readme.txt"):
        corpus.write(name, "x")
    corpus.write("empty.txt", "")
    report = corpus.run()
    assert report.unsupported == {"old.doc": "convert to .docx"}
    assert report.failed == {}
    assert report.empty == ["empty.txt"]


def test_undecodable_file_name_is_reported(corpus):
    try:
        with open(os.fsencode(corpus.dir) + b"/bad\xff.txt", "w") as handle:  # noqa: PTH123
            handle.write("x")
    except OSError:
        pytest.skip("this file system only allows Unicode names")
    assert list(corpus.run().failed) == ["bad?.txt"]


def test_embedding_is_batched(corpus, monkeypatch):
    monkeypatch.setattr(ingest_module, "_EMBED_BATCH", 4)
    corpus.write("a.txt", "word " * 1000)
    assert corpus.run().chunks_written > 4
    assert corpus.embedder.largest == 4


def test_scans_are_read_again_once_ocr_is_installed(corpus, monkeypatch):
    corpus.write("a.pdf", "stand-in")
    monkeypatch.setitem(
        extract_module._EXTRACTORS, ".pdf", lambda _: Document("page one", unread_pages=1)
    )
    monkeypatch.setattr(ingest_module, "ocr_available", lambda: False)
    assert corpus.run().added == ["a.pdf"]
    assert corpus.run().unchanged == ["a.pdf"]
    monkeypatch.setattr(ingest_module, "ocr_available", lambda: True)
    assert corpus.run().updated == ["a.pdf"]


def test_two_ingests_cannot_run_together(tmp_path):
    with (
        ingest_module._exclusive(tmp_path),
        pytest.raises(ConfigError, match="another ingest"),
        ingest_module._exclusive(tmp_path),
    ):
        pass
    with ingest_module._exclusive(tmp_path):
        """The lock is free again."""
