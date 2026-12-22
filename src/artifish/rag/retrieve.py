"""Find the passages that answer a question."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from types import TracebackType

from artifish.config import Settings
from artifish.rag.embed import Embedder, open_embedder
from artifish.rag.ingest import Manifest, data_dir_from, ingest
from artifish.rag.rerank import Reranker, open_reranker
from artifish.rag.store import IndexSpec, MemoryStore, VectorStore, open_store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    #: What the passages are ordered by: the reranker's relevance when there is
    #: one, otherwise cosine similarity.
    score: float
    chunk_id: str


class Retriever:
    """Vector search, a similarity threshold, then optional reranking."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker,
        *,
        candidate_k: int,
        top_k: int,
        min_similarity: float,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._candidate_k = candidate_k
        self._top_k = top_k
        self._min_similarity = min_similarity

    def __enter__(self) -> Retriever:
        return self

    def __exit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._store.close()

    def retrieve(self, query: str, top_k: int | None = None) -> list[Passage]:
        """The best passages, most relevant first. May be empty."""
        wanted = self._top_k if top_k is None else top_k
        if not query.strip() or wanted < 1:
            return []
        hits = self._store.query(self._embedder.embed_query(query), max(self._candidate_k, wanted))
        passages = [
            Passage(hit.text, hit.source, hit.score, hit.chunk_id)
            for hit in hits
            if hit.score >= self._min_similarity
        ]
        if hits and not passages:
            log.info(
                "no passage reached rag.min_similarity %.2f; the best of %d scored %.2f",
                self._min_similarity,
                len(hits),
                hits[0].score,
            )
        scores = self._reranker.scores(query, [passage.text for passage in passages])
        if scores is not None:
            passages = [replace(p, score=s) for p, s in zip(passages, scores, strict=True)]
            passages.sort(key=lambda passage: -passage.score)
        return _diversify(passages, wanted)


def _diversify(ranked: list[Passage], top_k: int) -> list[Passage]:
    """Keep one long document from filling the context.

    A source gets at most half of the places while other sources have something
    to offer; places nobody else wants go back to it.
    """
    limit = (top_k + 1) // 2
    taken: dict[str, int] = {}
    chosen: list[int] = []
    spare: list[int] = []
    for index, passage in enumerate(ranked):
        count = taken.get(passage.source, 0)
        (chosen if count < limit else spare).append(index)
        taken[passage.source] = count + 1
    return [ranked[index] for index in sorted((chosen + spare)[:top_k])]


def open_retriever(settings: Settings) -> Retriever:
    """Open the configured index for searching.

    With ``rag.store: memory`` the documents are indexed here and now, because
    that store starts empty in every process.
    """
    rag = settings.rag
    embedder = open_embedder(settings)
    spec = IndexSpec(embedder.model_id, embedder.dimension)
    store: VectorStore
    if rag.store == "memory":
        store = _index_in_memory(settings, embedder, spec)
    else:
        store = open_store(settings, spec=spec)
    return Retriever(
        embedder,
        store,
        open_reranker(settings),
        candidate_k=rag.candidate_k,
        top_k=rag.top_k,
        min_similarity=rag.min_similarity,
    )


def _index_in_memory(settings: Settings, embedder: Embedder, spec: IndexSpec) -> MemoryStore:
    folder = data_dir_from(settings)
    log.info("indexing %s in memory", folder)
    store = MemoryStore(spec, settings.rag.collection)
    manifest = Manifest(None, store.info().index_id)
    try:
        report = ingest(
            folder,
            store,
            embedder,
            manifest,
            chunk_chars=settings.rag.chunk_chars,
            chunk_overlap=settings.rag.chunk_overlap,
        )
    finally:
        manifest.close()
    for path, error in report.failed.items():
        log.warning("%s was not indexed: %s", path, error)
    for path in report.skipped_links:
        log.warning("%s was not indexed: linked folders and outside files are skipped", path)
    return store
