"""The behaviour every vector store must share.

The Chroma and Cassandra suites in ``tests/integration`` subclass these
contracts, so a difference between backends shows up as a failure here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from artifish.config import Settings
from artifish.errors import ConfigError, EndpointError
from artifish.rag.chunk import Chunk, chunk_id
from artifish.rag.store import IndexSpec, MemoryStore, VectorStore, open_store

SPEC = IndexSpec("model-a", 3)
Open = Callable[..., VectorStore]


def chunk(source: str, ordinal: int, text: str) -> Chunk:
    return Chunk(chunk_id(source, ordinal, text), source, ordinal, text)


class StoreContract:
    """Subclasses provide ``open``: ``open(spec, create=True)`` -> store."""

    @pytest.fixture
    def store(self, open: Open) -> Iterator[VectorStore]:
        store = open(SPEC)
        yield store
        store.close()

    def test_scores_are_cosine_similarity_best_first(self, store):
        chunks = [chunk("a.md", i, t) for i, t in enumerate(["same", "right angle", "opposite"])]
        # Lengths differ on purpose: only the direction may matter.
        store.upsert(chunks, [[2.0, 0.0, 0.0], [0.0, 5.0, 0.0], [-1.0, 0.0, 0.0]])
        hits = store.query([3.0, 0.0, 0.0], 10)
        assert [hit.text for hit in hits] == ["same", "right angle", "opposite"]
        assert [hit.score for hit in hits] == pytest.approx([1.0, 0.0, -1.0], abs=1e-5)
        assert (hits[0].source, hits[0].chunk_id) == ("a.md", chunks[0].id)

    def test_limit_and_empty_collection(self, store):
        assert store.query([1.0, 0.0, 0.0], 5) == []
        assert store.count() == 0
        store.upsert(
            [chunk("a", i, "x") for i in range(4)], [[1.0, float(i), 0.0] for i in range(4)]
        )
        assert len(store.query([1.0, 0.0, 0.0], 2)) == 2
        assert len(store.query([1.0, 0.0, 0.0], 5000)) == 4

    def test_upsert_is_idempotent(self, store):
        for _ in range(2):
            store.upsert([chunk("a", 0, "x")], [[1.0, 0.0, 0.0]])
        assert store.count() == 1

    def test_same_text_in_two_sources_is_kept_twice(self, store):
        store.upsert([chunk("a", 0, "x"), chunk("b", 0, "x")], [[1.0, 0.0, 0.0]] * 2)
        assert {hit.source for hit in store.query([1.0, 0.0, 0.0], 5)} == {"a", "b"}

    def test_delete_source_keeps_the_named_chunks_and_other_sources(self, store):
        old, new = chunk('it\'s/a "b".md', 0, "old"), chunk('it\'s/a "b".md', 0, "new")
        other = chunk("b.md", 0, "other")
        store.upsert([old, new, other], [[1.0, 0.0, 0.0]] * 3)
        store.delete_source(old.source, keep=[new.id])
        assert {hit.text for hit in store.query([1.0, 0.0, 0.0], 5)} == {"new", "other"}
        store.delete_source(old.source)
        store.delete_source("never-indexed.md")
        assert {hit.text for hit in store.query([1.0, 0.0, 0.0], 5)} == {"other"}
        assert store.count() == 1

    @pytest.mark.parametrize("vector", [[1.0, 0.0], [0.0, 0.0, 0.0], [1.0, float("nan"), 0.0]])
    def test_unusable_vectors_are_refused(self, store, vector):
        with pytest.raises(EndpointError):
            store.upsert([chunk("a", 0, "x")], [vector])
        with pytest.raises(EndpointError):
            store.query(vector, 1)
        assert store.count() == 0

    def test_info_names_the_model(self, store):
        info = store.info()
        assert (info.embedding_model, info.dimension) == ("model-a", 3)
        assert info.index_id


class PersistentStoreContract(StoreContract):
    def test_reopening_finds_the_same_index(self, store, open):
        store.upsert([chunk("a", 0, "x")], [[1.0, 0.0, 0.0]])
        for spec, create in ((SPEC, True), (SPEC, False), (None, False)):
            again = open(spec, create=create)
            assert again.count() == 1
            assert again.info() == store.info()
            again.close()

    def test_missing_collection_is_an_error_unless_creating(self, open):
        with pytest.raises(ConfigError, match="rag ingest"):
            open(SPEC, create=False)

    @pytest.mark.parametrize("other", [IndexSpec("model-b", 3), IndexSpec("model-a", 4)])
    def test_another_embedding_model_is_refused(self, store, open, other):
        for create in (True, False):
            with pytest.raises(ConfigError, match="--rebuild"):
                open(other, create=create)

    def test_recreated_collection_has_a_new_identity(self, store, open):
        store.upsert([chunk("a", 0, "x")], [[1.0, 0.0, 0.0]])
        store.drop()
        with pytest.raises(ConfigError, match="no collection"):
            open(SPEC, create=False)
        again = open(IndexSpec("model-b", 4))
        assert again.count() == 0
        assert again.info().index_id != store.info().index_id
        again.upsert([chunk("a", 0, "x")], [[1.0, 0.0, 0.0, 0.0]])
        assert again.query([1.0, 0.0, 0.0, 0.0], 1)[0].score == pytest.approx(1.0, abs=1e-5)
        again.close()


class TestMemoryStore(StoreContract):
    @pytest.fixture
    def open(self) -> Open:
        return lambda spec, create=True: MemoryStore(spec)


def test_memory_store_cannot_be_inspected_from_another_process():
    settings = Settings.model_validate({"rag": {"store": "memory"}})
    with pytest.raises(ConfigError, match="memory"):
        open_store(settings)
