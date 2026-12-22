"""Keep a collection in step with a directory of documents.

A SQLite manifest remembers what was indexed. For each file the order is:
write the new chunks, delete the stale ones, then record success. Stopping at
any point leaves the document searchable and the file marked for another try.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from artifish.config import Settings
from artifish.errors import ArtifishError, ConfigError
from artifish.fsio import sha256_file
from artifish.rag.chunk import CHUNKER_VERSION, chunk_text
from artifish.rag.embed import Embedder, open_embedder
from artifish.rag.extract import (
    EXTRACTOR_VERSION,
    LEGACY_FORMATS,
    extract,
    is_supported,
    ocr_available,
)
from artifish.rag.lock import LockHeldError, ProcessLock
from artifish.rag.store import IndexSpec, VectorStore, drop_collection, open_store

MANIFEST_NAME = "ingest.sqlite"
_EMBED_BATCH = 64

#: Called with (position, total, relative path, what happened).
Progress = Callable[[int, int, str, str], None]


# --- manifest ---------------------------------------------------------------


@dataclass(frozen=True)
class FileRecord:
    path: str
    status: str  # indexed | pending | failed
    sha256: str = ""
    fingerprint: str = ""
    #: Chunks known to be in the store. Empty while a write is in progress.
    chunk_ids: tuple[str, ...] = ()
    unread_pages: int = 0
    error: str = ""


class Manifest:
    """What is in one collection. Pass ``None`` to keep it in memory."""

    def __init__(self, path: Path | None, index_id: str) -> None:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._index_id = index_id
        self._db = sqlite3.connect(path or ":memory:")
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS files (index_id TEXT, path TEXT, status TEXT, "
                "sha256 TEXT, fingerprint TEXT, chunk_ids TEXT, unread_pages INTEGER, "
                "error TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP, "
                "PRIMARY KEY (index_id, path))"
            )

    def records(self) -> dict[str, FileRecord]:
        rows = self._db.execute(
            "SELECT path, status, sha256, fingerprint, chunk_ids, unread_pages, error "
            "FROM files WHERE index_id = ? ORDER BY path",
            (self._index_id,),
        )
        return {
            path: FileRecord(path, status, sha, mark, tuple(json.loads(ids)), pages, error)
            for path, status, sha, mark, ids, pages, error in rows
        }

    def save(self, record: FileRecord) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO files (index_id, path, status, sha256, fingerprint, "
                "chunk_ids, unread_pages, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self._index_id,
                    record.path,
                    record.status,
                    record.sha256,
                    record.fingerprint,
                    json.dumps(record.chunk_ids),
                    record.unread_pages,
                    record.error,
                ),
            )

    def remove(self, path: str) -> None:
        with self._db:
            self._db.execute(
                "DELETE FROM files WHERE index_id = ? AND path = ?", (self._index_id, path)
            )

    def forget_index(self, index_id: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM files WHERE index_id = ?", (index_id,))

    def close(self) -> None:
        self._db.close()


@contextmanager
def _exclusive(state_dir: Path) -> Iterator[None]:
    """Allow one ingest at a time."""
    with closing(ProcessLock(state_dir / "ingest.lock", timeout_s=0)) as lock:
        try:
            with lock.held():
                yield
        except LockHeldError as exc:
            raise ConfigError("another ingest is running; wait for it to finish") from exc


# --- scanning ---------------------------------------------------------------


@dataclass
class Scan:
    files: dict[str, Path] = field(default_factory=dict)
    #: Office 97 files, with what to convert them to.
    unsupported: dict[str, str] = field(default_factory=dict)
    #: Links to folders, to files outside the directory, or to nothing.
    skipped_links: list[str] = field(default_factory=list)
    #: Directories or names that could not be read, with the reason.
    unreadable: dict[str, str] = field(default_factory=dict)


def scan_files(data_dir: Path) -> Scan:
    """Find the files to index below ``data_dir``, keyed by relative path."""
    if not data_dir.is_dir():
        raise ConfigError(f"data directory not found: {data_dir}")
    root = data_dir.resolve()
    scan = Scan()

    def unreadable(error: OSError) -> None:
        # os.walk ignores these by default, which would make every document
        # below look deleted.
        where = Path(error.filename).relative_to(root).as_posix()
        scan.unreadable[_displayable(where)] = error.strerror or type(error).__name__

    for folder, folders, names in os.walk(root, onerror=unreadable):
        visible = sorted(name for name in folders if not name.startswith("."))
        folders[:] = [name for name in visible if not Path(folder, name).is_symlink()]
        for name in set(visible) - set(folders):
            linked = Path(folder, name).relative_to(root).as_posix()
            scan.skipped_links.append(_displayable(linked))
        for name in sorted(names):
            path = Path(folder, name)
            relative = path.relative_to(root).as_posix()
            # '~$' marks the lock files Office leaves next to open documents.
            if name.startswith((".", "~$")):
                continue
            if is_supported(path):
                _classify(scan, root, path, relative)
            elif path.is_symlink() and not os.path.exists(path):  # noqa: PTH110
                # Perhaps a folder on a share that is not mounted. Path.exists
                # would raise when the target may not be looked at.
                scan.skipped_links.append(_displayable(relative))
            elif path.suffix.lower() in LEGACY_FORMATS:
                scan.unsupported[relative] = f"convert to {LEGACY_FORMATS[path.suffix.lower()]}"
    scan.skipped_links.sort()
    return scan


def _displayable(path: str) -> str:
    """Python marks undecodable bytes in names with characters that cannot be printed."""
    return path.encode("utf-8", "replace").decode("utf-8")


def _classify(scan: Scan, root: Path, path: Path, relative: str) -> None:
    try:
        relative.encode("utf-8")
    except UnicodeEncodeError:
        scan.unreadable[_displayable(relative)] = "the name is not valid UTF-8; rename it"
        return
    if path.is_symlink() and not _leads_to_a_file_in(root, path):
        scan.skipped_links.append(relative)
        return
    try:
        regular = path.is_file()
    except OSError:
        regular = True  # keep it, so that reading it reports the real problem
    if regular:
        scan.files[relative] = path


def _leads_to_a_file_in(root: Path, link: Path) -> bool:
    try:
        return link.resolve(strict=True).is_relative_to(root)
    except PermissionError:
        return True  # keep it, so that reading it reports the real problem
    except (OSError, RuntimeError):  # broken, or a loop
        return False


# --- ingestion --------------------------------------------------------------


@dataclass
class Report:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    #: Gone from disk but still indexed, because pruning was turned off.
    missing: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    empty: list[str] = field(default_factory=list)
    unsupported: dict[str, str] = field(default_factory=dict)
    skipped_links: list[str] = field(default_factory=list)
    chunks_written: int = 0


def ingest(
    data_dir: Path,
    store: VectorStore,
    embedder: Embedder,
    manifest: Manifest,
    *,
    chunk_chars: int,
    chunk_overlap: int,
    prune: bool = True,
    allow_empty: bool = False,
    progress: Progress | None = None,
) -> Report:
    """Index new and changed files and drop the chunks of deleted ones.

    A file that cannot be read is recorded in the report and tried again on the
    next run. A failing store or embedding model ends the run.
    """
    # Checks the two sizes before anything is written.
    chunk_text("", source="", max_chars=chunk_chars, overlap=chunk_overlap)
    scan = scan_files(data_dir)
    known = manifest.records()
    gone = [path for path in known if path not in scan.files and not _hidden(path, scan)]
    if prune and not allow_empty:
        _refuse_to_empty(known, gone, data_dir)

    report = Report(
        failed=dict(scan.unreadable),
        unsupported=scan.unsupported,
        skipped_links=scan.skipped_links,
    )
    worker = _Worker(store, embedder, manifest, chunk_chars, chunk_overlap, report)
    for position, (relative, path) in enumerate(scan.files.items(), start=1):
        outcome = worker.process(relative, path, known.get(relative))
        if progress:
            progress(position, len(scan.files), relative, outcome)
    if prune:
        for relative in gone:
            store.delete_source(relative)
            manifest.remove(relative)
        report.removed = gone
    else:
        report.missing = gone
    return report


def _hidden(path: str, scan: Scan) -> bool:
    """Whether a missing file sits below a directory that could not be read."""
    return any(folder == "." or path.startswith(f"{folder}/") for folder in scan.unreadable)


def _refuse_to_empty(known: dict[str, FileRecord], gone: list[str], data_dir: Path) -> None:
    indexed = {
        path for path, record in known.items() if record.chunk_ids or record.status == "pending"
    }
    if indexed and indexed <= set(gone):
        raise ConfigError(
            f"none of the {len(indexed)} indexed documents exist in {data_dir}. If the directory "
            "is not mounted or rag.data_dir is wrong, fix that; to remove them all from the "
            "index, repeat with --allow-empty"
        )


@dataclass
class _Worker:
    store: VectorStore
    embedder: Embedder
    manifest: Manifest
    chunk_chars: int
    chunk_overlap: int
    report: Report

    def __post_init__(self) -> None:
        self.fingerprint = (
            f"{EXTRACTOR_VERSION}.{CHUNKER_VERSION}:{self.chunk_chars}:{self.chunk_overlap}:"
            f"{self.embedder.model_id}"
        )
        self.ocr = ocr_available()

    def process(self, relative: str, path: Path, old: FileRecord | None) -> str:
        try:
            # Hashed before reading: if the file changes in between, the next
            # run sees a different hash and corrects the index.
            digest = sha256_file(path)
            if old is not None and self._is_current(old, digest):
                self.report.unchanged.append(relative)
                return "unchanged"
            document = extract(path)
        except (ArtifishError, OSError) as exc:
            return self._fail(relative, old, str(exc))

        chunks = chunk_text(
            document.text,
            source=relative,
            max_chars=self.chunk_chars,
            overlap=self.chunk_overlap,
            headings=document.headings,
        )
        # Chunks that did not change are in the store already, which makes
        # re-indexing a log that only grew cheap.
        stored = set(old.chunk_ids) if old and old.fingerprint == self.fingerprint else set()
        fresh = [chunk for chunk in chunks if chunk.id not in stored]
        self.manifest.save(FileRecord(relative, "pending"))
        for start in range(0, len(fresh), _EMBED_BATCH):
            batch = fresh[start : start + _EMBED_BATCH]
            self.store.upsert(batch, self.embedder.embed_documents([c.text for c in batch]))
        ids = tuple(chunk.id for chunk in chunks)
        self.store.delete_source(relative, keep=ids)
        self.manifest.save(
            FileRecord(relative, "indexed", digest, self.fingerprint, ids, document.unread_pages)
        )
        self.report.chunks_written += len(fresh)
        if not chunks:
            self.report.empty.append(relative)
        (self.report.updated if old else self.report.added).append(relative)
        return f"{len(chunks)} chunks"

    def _is_current(self, old: FileRecord, digest: str) -> bool:
        return (
            old.status == "indexed"
            and old.sha256 == digest
            and old.fingerprint == self.fingerprint
            # Scanned pages that were skipped are worth another look once OCR exists.
            and not (old.unread_pages and self.ocr)
        )

    def _fail(self, relative: str, old: FileRecord | None, error: str) -> str:
        """Record the failure but keep what is known about the version in the store."""
        previous = old or FileRecord(relative, "failed")
        self.manifest.save(
            FileRecord(
                relative,
                "failed",
                previous.sha256,
                previous.fingerprint,
                previous.chunk_ids,
                previous.unread_pages,
                error,
            )
        )
        self.report.failed[relative] = error
        return f"failed: {error}"


def data_dir_from(settings: Settings, override: Path | None = None) -> Path:
    data_dir = override or settings.rag.data_dir
    if data_dir is None:
        raise ConfigError("no documents to index: set rag.data_dir or pass --data-dir")
    return data_dir


def run_ingest(
    settings: Settings,
    *,
    data_dir: Path | None = None,
    prune: bool = True,
    allow_empty: bool = False,
    rebuild: bool = False,
    progress: Progress | None = None,
) -> Report:
    """Open everything ``settings`` names and run :func:`ingest`."""
    rag = settings.rag
    folder = data_dir_from(settings, data_dir)
    if rag.store == "memory":
        raise ConfigError(
            "rag.store 'memory' is rebuilt from rag.data_dir whenever it is opened, so there is "
            "nothing to ingest; use chroma or cassandra for a lasting index"
        )
    if rebuild and not allow_empty and not scan_files(folder).files:
        raise ConfigError(f"{folder} holds no documents, so --rebuild would leave an empty index")
    embedder = open_embedder(settings)
    spec = IndexSpec(embedder.model_id, embedder.dimension)
    with _exclusive(rag.state_dir):
        dropped = drop_collection(settings) if rebuild else None
        with (
            closing(open_store(settings, spec=spec, create=True)) as store,
            closing(Manifest(rag.state_dir / MANIFEST_NAME, store.info().index_id)) as manifest,
        ):
            if dropped:
                manifest.forget_index(dropped)
            return ingest(
                folder,
                store,
                embedder,
                manifest,
                chunk_chars=rag.chunk_chars,
                chunk_overlap=rag.chunk_overlap,
                prune=prune,
                allow_empty=allow_empty,
                progress=progress,
            )
