from types import SimpleNamespace

import pytest

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import embed_query
from hcal_kb.retrieval import search_chunks


class FakeEmbeddings:
    def __init__(self, vector):
        self.vector = vector
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=self.vector)]
        )


class FakeClient:
    def __init__(self, vector):
        self.embeddings = FakeEmbeddings(vector)


def test_embed_query_uses_query_prefix():
    client = FakeClient([0.1, 0.2, 0.3])
    settings = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimensions=3,
    )

    vector = embed_query(
        client, settings, "How do I access RSManager?"
    )

    assert vector == [0.1, 0.2, 0.3]
    assert client.embeddings.calls[0]["input"] == [
        "query: How do I access RSManager?"
    ]


def test_embed_query_rejects_wrong_dimensions():
    client = FakeClient([0.1, 0.2])
    settings = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimensions=3,
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        embed_query(client, settings, "Test query")


def test_search_chunks_uses_embedding_and_database():
    client = FakeClient([0.1, 0.2, 0.3])

    class FakeDatabase:
        def __init__(self):
            self.calls = []

        def search_chunks(self, vector, limit):
            self.calls.append((vector, limit))
            return [{"chunk_id": "chunk-1"}]

    database = FakeDatabase()
    settings = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimensions=3,
    )

    results = search_chunks(
        settings,
        "How do I access RSManager?",
        limit=3,
        client=client,
        database=database,
    )

    assert results == [{"chunk_id": "chunk-1"}]
    assert database.calls == [([0.1, 0.2, 0.3], 3)]


def test_search_chunks_rejects_empty_query():
    settings = SimpleNamespace()

    with pytest.raises(ValueError, match="must not be empty"):
        search_chunks(settings, "  ", client=object(), database=object())


def test_search_chunks_rejects_invalid_limit():
    settings = SimpleNamespace()

    with pytest.raises(ValueError, match="between 1 and 50"):
        search_chunks(
            settings,
            "Test query",
            limit=0,
            client=object(),
            database=object(),
        )


def test_arcadedb_search_chunks_returns_source_metadata():
    database = object.__new__(ArcadeDB)
    calls = []

    def fake_query(sql):
        calls.append(sql)

        if "vectorNeighbors" in sql:
            return [{
                "chunk_rid": "#2:1",
                "chunk_id": "chunk-1",
                "text": "How to access RSManager",
                "document_url": "https://example.org/rsmanager",
                "distance": 0.12,
            }]

        if "FROM Document" in sql:
            return [{"title": "RSManager instructions"}]

        raise AssertionError(f"Unexpected SQL: {sql}")

    database.query = fake_query

    results = database.search_chunks([0.1, 0.2, 0.3], limit=3)

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk-1"
    assert results[0]["document_title"] == "RSManager instructions"
    assert results[0]["document_url"] == "https://example.org/rsmanager"
    assert results[0]["distance"] == 0.12

    assert "vectorNeighbors" in calls[0]
    assert "'Chunk[embedding]'" in calls[0]
    assert "FROM Document" in calls[1]
