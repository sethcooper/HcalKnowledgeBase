from types import SimpleNamespace

import pytest

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import embed_query
from hcal_kb.retrieval import (
    build_conjunctive_query,
    build_incident_queries,
    build_keyword_query,
    build_phrase_query,
    build_table_count_query,
    reciprocal_rank_fusion,
    search_chunks,
    search_incidents,
    search_table_counts,
    search_undated_incidents,
    search_with_documentation,
    table_rows_by_year,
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


class FakeIncidentDatabase:
    def __init__(self, results=()):
        self.results = list(results)
        self.calls = []

    def search_incidents_full_text(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.results


def test_search_incidents_passes_filters_and_preserves_order():
    rows = [
        {"chunk_id": "new", "incident_date": "2026-03-18"},
        {"chunk_id": "old", "incident_date": "2025-02-12"},
    ]
    database = FakeIncidentDatabase(rows)

    results = search_incidents(
        SimpleNamespace(),
        "bad data rate",
        limit=7,
        start_date="2025-01-01",
        end_date="2026-12-31",
        database=database,
    )

    assert results == rows
    assert len(database.calls) == 1
    assert database.calls[0][1] == {
        "limit": 7,
        "start_date": "2025-01-01",
        "end_date": "2026-12-31",
        "newest_first": True,
    }


def test_search_incidents_skips_database_without_meaningful_terms():
    database = FakeIncidentDatabase()

    assert search_incidents(
        SimpleNamespace(), "when was the last time?", database=database
    ) == []
    assert database.calls == []


@pytest.mark.parametrize("query", ["", "  ", None])
def test_search_incidents_rejects_empty_query(query):
    with pytest.raises(ValueError, match="must not be empty"):
        search_incidents(SimpleNamespace(), query, database=object())


@pytest.mark.parametrize("limit", [0, 501, True, "10"])
def test_search_incidents_rejects_invalid_limit(limit):
    with pytest.raises(ValueError, match="Search limit"):
        search_incidents(
            SimpleNamespace(), "bad data", limit=limit, database=object()
        )


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "When was the last time a bad data rate error occurred "
            "in CMS HCAL?",
            ['"bad data rate"', "bad AND data AND rate"],
        ),
        (
            "What is the most recent bad data rate issue?",
            ['"bad data rate"', "bad AND data AND rate"],
        ),
        # Identifiers are required alongside the description.
        (
            "last bad data rate on HBP12",
            ['"bad data rate" AND hbp12', "bad AND data AND rate AND hbp12"],
        ),
        ("latest problem with HBP12", ["hbp12"]),
        ("last issue on HBHE.CR35", ["hbhe.cr35"]),
        # Long descriptions also match on any three-word phrase.
        (
            "last HF server communication loss",
            [
                '"hf server communication loss"',
                '("hf server communication" OR "server communication loss")',
                "hf AND server AND communication AND loss",
            ],
        ),
        ("last deadtime", ["deadtime"]),
        ("the last error", ["error"]),
        ("when was it", []),
    ],
)
def test_build_incident_queries(question, expected):
    assert build_incident_queries(question) == expected


def test_search_incidents_stops_at_first_query_with_results():
    class Database(FakeIncidentDatabase):
        def search_incidents_full_text(self, query, **kwargs):
            super().search_incidents_full_text(query, **kwargs)
            return [] if query.startswith('"') else self.results

    row = {"chunk_id": "chunk-1", "incident_date": "2026-02-12"}
    database = Database([row])

    assert search_incidents(
        SimpleNamespace(), "last bad data rate", database=database
    ) == [row]
    assert [query for query, _ in database.calls] == [
        '"bad data rate"', "bad AND data AND rate",
    ]


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, [2026, 2025, 2024]),
        ({"newest_first": False}, [2024, 2025, 2026]),
        ({"start_date": "2025-01-01"}, [2026, 2025]),
        ({"end_date": "2025-06-30"}, [2025, 2024]),
    ],
)
def test_search_undated_incidents_filters_and_sorts_by_year(
    options, expected
):
    class Database:
        queries = []

        def search_undated_incident_text(self, query):
            self.queries.append(query)
            return [
                {"document_title": title}
                for title in (
                    "Summary of 2025 issues",
                    "Summary of 2026 issues",
                    "HCAL operations",
                    "Summary of 2024 issues",
                )
            ]

    database = Database()
    results = search_undated_incidents(
        SimpleNamespace(), "last bad data rate", database=database, **options
    )

    assert [item["undated_year"] for item in results] == expected
    assert set(database.queries) == {'"bad data rate"'}


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "How many wrong bias voltage issues did we have in 2025?",
            '"table rows" AND ("bias voltage" OR bv)',
        ),
        (
            "How many BV upsets were there?",
            '"table rows" AND ("bias voltage" OR bv)',
        ),
        (
            "How many bad fibers did we have in 2025?",
            '"table rows" AND (bad OR fibers)',
        ),
        ("How many issues did we have in 2025?", ""),
    ],
)
def test_build_table_count_query(question, expected):
    assert build_table_count_query(question) == expected


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (None, None, {2024: 40, 2025: 53, 2026: 9}),
        ("2025-01-01", "2025-12-31", {2025: 53}),
        ("2025-06-01", None, {2025: 53, 2026: 9}),
        ("2022-01-01", "2023-12-31", {}),
    ],
)
def test_table_rows_by_year(start, end, expected):
    # Line breaks are stored as spaces. Two tables for 2025 are added up.
    text = (
        "2024: 40 table rows 2025: 51 table rows 2025 (HF): 2 table rows "
        "Limits: 7 table rows 2026: 9 table rows Upsets in 2023"
    )

    assert table_rows_by_year(text, start, end) == expected


def test_search_table_counts_looks_beyond_the_first_matches():
    class Database:
        def search_chunks_full_text(self, query, limit):
            assert limit == 50
            return [
                {"chunk_id": f"other-{index}", "text": "BV: 3 table rows"}
                for index in range(20)
            ] + [{"chunk_id": "upsets", "text": "2025: 51 table rows BV"}]

    results = search_table_counts(
        SimpleNamespace(), "how many BV issues in 2025?",
        "2025-01-01", "2025-12-31", database=Database(),
    )

    assert [item["chunk_id"] for item in results] == ["upsets"]
    assert results[0]["table_rows"] == {2025: 51}


class FakeCrowdedDatabase:
    """Incidents always rank first; documentation has its own search."""

    def __init__(self, incidents, documentation):
        self.incidents = [
            {"chunk_id": f"incident-{n}", "incident_date": "2025-01-01"}
            for n in range(incidents)
        ]
        self.documentation = [
            {"chunk_id": f"page-{n}"} for n in range(documentation)
        ]

    def search_chunks(self, vector, limit, documentation_only=False):
        if documentation_only:
            return self.documentation[:limit]
        return (self.incidents + self.documentation)[:limit]

    def search_chunks_full_text(self, query, limit, documentation_only=False):
        return []


@pytest.mark.parametrize(
    "incidents, documentation, expected",
    [
        (
            50, 50,
            [f"incident-{n}" for n in range(5)]
            + ["page-0", "page-1", "page-2"],
        ),
        # Already enough documentation: nothing changes.
        (1, 9, ["incident-0", "page-0", "page-1", "page-2", "page-3"]),
        # Some documentation: only the missing part is added.
        (
            4, 9,
            [f"incident-{n}" for n in range(4)]
            + ["page-0", "page-1", "page-2"],
        ),
        (
            50, 0,
            [f"incident-{n}" for n in range(5)],
        ),
    ],
)
def test_search_with_documentation(incidents, documentation, expected):
    results = search_with_documentation(
        SimpleNamespace(embedding_model="m", embedding_dimensions=1),
        "FED blocking",
        client=FakeClient([0.1]),
        database=FakeCrowdedDatabase(incidents, documentation),
    )

    assert [item["chunk_id"] for item in results] == expected
