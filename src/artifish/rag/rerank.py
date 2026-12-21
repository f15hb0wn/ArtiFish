"""Second-stage ranking of the passages found by vector search."""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from typing import Any, Protocol

from artifish.config import Settings
from artifish.deps import require
from artifish.errors import ConfigError

LEXICAL = "lexical"


class Reranker(Protocol):
    def scores(self, query: str, texts: Sequence[str]) -> list[float] | None:
        """Relevance of each text, higher is better; None keeps the given order."""
        ...


def open_reranker(settings: Settings) -> Reranker:
    model = settings.rag.reranker_model
    if model is None:
        return NoRerank()
    if model == LEXICAL:
        return LexicalReranker()
    token = settings.hub.token
    return CrossEncoderReranker(model, token=token.get_secret_value() if token else None)


class NoRerank:
    def scores(self, query: str, texts: Sequence[str]) -> list[float] | None:
        return None


class LexicalReranker:
    """Share of the query's words found in the text. For tests and demonstrations."""

    def scores(self, query: str, texts: Sequence[str]) -> list[float] | None:
        wanted = set(re.findall(r"\w+", query.lower()))
        return [
            len(wanted & set(re.findall(r"\w+", text.lower()))) / max(1, len(wanted))
            for text in texts
        ]


class CrossEncoderReranker:
    """A cross-encoder reads query and passage together, so it judges relevance
    better than comparing two vectors, at the price of one model pass per pair.
    """

    def __init__(self, model_id: str, *, token: str | None = None) -> None:
        self.model_id = model_id
        self._token = token
        self._lock = threading.Lock()
        self._model: Any = None

    def scores(self, query: str, texts: Sequence[str]) -> list[float] | None:
        if not texts:
            return []
        with self._lock:
            if self._model is None:
                self._model = self._load()
            values = self._model.predict([(query, text) for text in texts], show_progress_bar=False)
        return [float(value) for value in values]

    def _load(self) -> Any:
        library = require("sentence_transformers", extra="rag")
        try:
            return library.CrossEncoder(self.model_id, token=self._token)
        except Exception as exc:
            raise ConfigError(
                f"cannot load reranker '{self.model_id}' ({type(exc).__name__}: {exc}). "
                "Check rag.reranker_model and the network, or set it to null to skip reranking"
            ) from exc
