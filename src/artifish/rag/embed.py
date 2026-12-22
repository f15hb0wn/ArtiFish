"""Text embeddings.

Queries and documents are embedded by different methods because retrieval
models are trained that way: several expect an instruction in front of the
query only, and leaving it out costs recall without any visible error.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

from artifish.config import Settings
from artifish.deps import require
from artifish.errors import ConfigError

HASHING = "hashing"

Vector = list[float]


class Embedder(Protocol):
    """Produces unit-length vectors."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


def open_embedder(settings: Settings) -> Embedder:
    if settings.rag.embedding_model == HASHING:
        return HashingEmbedder()
    token = settings.hub.token
    return SentenceTransformerEmbedder(
        settings.rag.embedding_model, token=token.get_secret_value() if token else None
    )


class HashingEmbedder:
    """Feature-hashed bag of words: texts that share words are similar.

    Needs no model and no download. It knows nothing about meaning, so it is
    for tests and demonstrations only. Its similarities are also much lower
    than a neural model's; use ``rag.min_similarity`` of about 0.05 with it.
    """

    model_id = HASHING
    dimension = 1024

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        vector = [0.0] * self.dimension
        for word, count in Counter(re.findall(r"\w+", text.lower())).items():
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            # Slot 0 is kept for text without any words: a zero vector has no
            # direction and Cassandra rejects it.
            slot = 1 + int.from_bytes(digest, "big") % (self.dimension - 1)
            vector[slot] += 1.0 + math.log(count)
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[0] = norm = 1.0
        return [value / norm for value in vector]


# Query instructions from the model cards, for models that do not carry them
# in their own configuration. The documents take no instruction except for E5.
_KNOWN_PROMPTS: tuple[tuple[str, str, str], ...] = (
    (
        r"bge-(small|base|large)-en(-v1\.5)?$",
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    (
        r"bge-(small|base|large)-zh(-v1\.5)?$",
        "为这个句子生成表示以用于检索相关文章：",  # noqa: RUF001 - the colon is part of it
        "",
    ),
    (r"e5-(small|base|large)(-v2)?$", "query: ", "passage: "),
)


def known_prompts(model_id: str) -> tuple[str, str]:
    """The ``(query, document)`` prefixes a model was trained with, or empty strings."""
    for pattern, query, document in _KNOWN_PROMPTS:
        if re.search(pattern, model_id.rstrip("/\\"), re.IGNORECASE):
            return query, document
    return "", ""


class SentenceTransformerEmbedder:
    """Loads the model on first use and serialises calls to it.

    The lock covers encoding as well as loading: fast tokenizers raise
    "Already borrowed" when two threads use one at the same time.
    """

    def __init__(self, model_id: str, *, token: str | None = None, batch_size: int = 32) -> None:
        self.model_id = model_id
        self._token = token
        self._batch_size = batch_size
        self._lock = threading.Lock()
        self._model: Any = None
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = len(self.embed_query("dimension"))
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        return self._encode(list(texts), role="document")

    def embed_query(self, text: str) -> Vector:
        return self._encode([text], role="query")[0]

    def _encode(self, texts: list[str], *, role: str) -> list[Vector]:
        with self._lock:
            if self._model is None:
                self._model = self._load()
            query, document = known_prompts(self.model_id)
            known = query if role == "query" else document
            encode = self._model.encode_query if role == "query" else self._model.encode_document
            vectors = encode(
                texts,
                # None lets the library apply the prompts the model itself defines.
                prompt=None if any(self._model.prompts.values()) else known or None,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        result: list[Vector] = vectors.tolist()
        return result

    def _load(self) -> Any:
        library = require("sentence_transformers", extra="rag")
        try:
            return library.SentenceTransformer(self.model_id, token=self._token)
        except Exception as exc:
            # Offline, misspelt and gated models each raise a different type.
            raise ConfigError(
                f"cannot load embedding model '{self.model_id}' ({type(exc).__name__}: {exc}). "
                "Check rag.embedding_model and the network, or set it to a local directory"
            ) from exc
