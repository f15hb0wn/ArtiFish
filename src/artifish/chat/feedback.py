"""Ratings of answers, kept as JSONL so they can become training or eval data."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from artifish.chat.session import Exchange
from artifish.errors import ArtifishError
from artifish.redact import redact

FILE_NAME = "feedback.jsonl"


class FeedbackLog:
    """Appends one line per rating to a file only its owner can read."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / FILE_NAME
        self._lock = threading.Lock()

    def record(self, exchange: Exchange, *, rating: str, model: str) -> None:
        """Store a rating. Credentials pasted into the conversation are masked."""
        row = {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "rating": rating,
            "model": model,
            "messages": [
                {"role": "user", "content": redact(exchange.question)},
                {"role": "assistant", "content": redact(exchange.answer)},
            ],
            "sources": [redact(p.source) for p in exchange.sources],
        }
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8", "replace")
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "ab") as handle:
                    # The mode above only applies to a new file.
                    self.path.chmod(0o600)
                    handle.write(line)
        except OSError as exc:
            raise ArtifishError(
                f"cannot save feedback to {self.path}: {exc.strerror}; check chat.feedback_dir"
            ) from exc
