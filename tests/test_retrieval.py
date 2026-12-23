from types import SimpleNamespace

import pytest

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import embed_query
from hcal_kb.retrieval import (
    build_conjunctive_query,
    build_keyword_query,
    build_phrase_query,
    reciprocal_rank_fusion,
    search_chunks,
)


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


def test_search_chunks_uses_all_retrieval_methods():
    client = FakeClient([0.1, 0.2, 0.3])

    class FakeDatabase:
        def __init__(self):
            self.calls = []

        def search_chunks(self, vector, limit):
            self.calls.append(("vector", vector, limit))
            return [
                {"chunk_id": "vector-1", "text": "Vector result"}
            ]

        def search_chunks_full_text(self, query, limit):
            self.calls.append(("full_text", query, limit))

            if query.startswith("bad OR"):
                return [
                    {"chunk_id": "keyword-1", "text": "Broad result"}
                ]

            if query == "bad AND data AND rate":
                return [
                    {"chunk_id": "conjunctive-1", "text": "Conjunctive result"}
                ]

            if '"bad data rate"' in query:
                return [
                    {"chunk_id": "phrase-1", "text": "Phrase result"}
                ]

            raise AssertionError(f"Unexpected full-text query: {query}")

    database = FakeDatabase()
    settings = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimensions=3,
    )

    results = search_chunks(
        settings,
        "When was the last time a bad data rate error occurred "
        "in CMS HCAL?",
        limit=5,
        client=client,
        database=database,
    )

    assert {item["chunk_id"] for item in results} == {
        "vector-1",
        "keyword-1",
        "conjunctive-1",
        "phrase-1",
    }

    assert database.calls[0] == (
        "vector", [0.1, 0.2, 0.3], 20
    )

    full_text_calls = [
        call for call in database.calls
        if call[0] == "full_text"
    ]

    assert len(full_text_calls) == 3
    assert full_text_calls[0][1] == (
        "bad OR data OR rate OR error OR occurred OR cms OR hcal"
    )
    assert full_text_calls[1][1] == "bad AND data AND rate"
    assert '"bad data rate"' in full_text_calls[2][1]
    assert all(call[2] == 20 for call in full_text_calls)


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


def test_build_keyword_query_removes_question_words():
    result = build_keyword_query(
        "When was the last time a bad data rate error occurred "
        "in CMS HCAL?"
    )

    assert result == (
        "bad OR data OR rate OR error OR occurred OR cms OR hcal"
    )


def test_build_keyword_query_removes_duplicates():
    assert build_keyword_query("bad data rate bad data") == (
        "bad OR data OR rate"
    )


def test_build_keyword_query_returns_empty_for_stop_words():
    assert build_keyword_query("when was it in the") == ""


def test_reciprocal_rank_fusion_combines_both_rankings():
    vector_results = [
        {"chunk_id": "chunk-1", "text": "Vector first"},
        {"chunk_id": "chunk-2", "text": "Vector second"},
    ]

    keyword_results = [
        {"chunk_id": "chunk-2", "text": "Keyword first"},
        {"chunk_id": "chunk-3", "text": "Keyword second"},
    ]

    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
        limit=3,
    )

    # chunk-2 appears in both lists and should rank first.
    assert [item["chunk_id"] for item in results] == [
        "chunk-2",
        "chunk-1",
        "chunk-3",
    ]

    assert results[0]["vector_rank"] == 2
    assert results[0]["keyword_rank"] == 1
    assert results[0]["retrieval_score"] > results[1]["retrieval_score"]


def test_reciprocal_rank_fusion_respects_limit():
    results = reciprocal_rank_fusion(
        [{"chunk_id": f"chunk-{i}"} for i in range(10)],
        [],
        limit=3,
    )

    assert len(results) == 3


def test_reciprocal_rank_fusion_handles_empty_results():
    assert reciprocal_rank_fusion([], [], limit=5) == []


def test_build_conjunctive_query_uses_first_three_meaningful_terms():
    result = build_conjunctive_query(
        "When was the last time a bad data rate error occurred "
        "in CMS HCAL?"
    )

    assert result == "bad AND data AND rate"


def test_build_phrase_query_includes_distinctive_phrase():
    result = build_phrase_query(
        "When was the last time a bad data rate error occurred "
        "in CMS HCAL?"
    )

    assert '"bad data rate"' in result
    assert '"data rate error"' in result


def test_build_phrase_query_returns_empty_for_one_meaningful_term():
    assert build_phrase_query("When was it?") == ""


def test_build_phrase_query_uses_two_terms_when_only_two_are_available():
    assert build_phrase_query("bad data") == '"bad data"'


def test_reciprocal_rank_fusion_rewards_multiple_retrieval_methods():
    results = reciprocal_rank_fusion(
        vector_results=[
            {"chunk_id": "vector-only"},
            {"chunk_id": "shared"},
        ],
        keyword_results=[
            {"chunk_id": "keyword-only"},
        ],
        limit=5,
        additional_ranked_lists=[
            ("conjunctive", [{"chunk_id": "shared"}]),
            ("phrase", [{"chunk_id": "shared"}]),
        ],
    )

    assert results[0]["chunk_id"] == "shared"
    assert results[0]["vector_rank"] == 2
    assert results[0]["conjunctive_rank"] == 1
    assert results[0]["phrase_rank"] == 1
