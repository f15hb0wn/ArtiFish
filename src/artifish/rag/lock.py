"""A lock between processes."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class LockHeldError(Exception):
    """Another process kept the lock for longer than the timeout."""


class ProcessLock:
    """A re-entrant lock shared by every process that names the same file.

    SQLite's file locking works on every platform and, unlike a lock file, is
    released by the operating system when the process that holds it dies.
    """

    def __init__(self, path: Path, *, timeout_s: float) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(
            path, timeout=timeout_s, isolation_level=None, check_same_thread=False
        )
        self._threads = threading.RLock()
        self._depth = 0

    @contextmanager
    def held(self) -> Iterator[None]:
        with self._threads:
            if self._depth == 0:
                try:
                    self._db.execute("BEGIN EXCLUSIVE")
                except sqlite3.OperationalError as exc:
                    raise LockHeldError(f"another process holds {self._path}") from exc
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    self._db.execute("ROLLBACK")

    def close(self) -> None:
        with self._threads:
            self._db.close()
