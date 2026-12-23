import math
import httpx
import pytest

from hcal_kb.arcadedb import ArcadeDB, sql_literal


def test_sql_literal_normalizes_newlines_and_quotes():
    value = "first line\nsecond 'quoted' line"
    result = sql_literal(value)

    assert "\n" not in result
    assert "first line second" in result
    assert "\\'" in result


def test_embedding_literal_formats_values():
    result = ArcadeDB.embedding_literal([0.1, -0.25, 1])

    assert result == "[0.1, -0.25, 1.0]"


def test_embedding_literal_rejects_empty_vector():
    with pytest.raises(ValueError, match="empty"):
        ArcadeDB.embedding_literal([])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_embedding_literal_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="non-finite"):
        ArcadeDB.embedding_literal([0.1, value])


def test_insert_chunk_uses_embedding_formatter():
    database = ArcadeDB.__new__(ArcadeDB)
    commands = []
    queries = []

    def fake_query(sql):
        queries.append(sql)
        if "SELECT FROM Chunk" in sql:
            if len([item for item in queries if "SELECT FROM Chunk" in item]) == 1:
                return []
            return [{"@rid": "#12:1"}]
        return []

    database.query = fake_query
    database.command = commands.append

    result = database.insert_chunk(
        "#10:1",
        "chunk-id",
        "A test chunk",
        [0.1, 0.2],
        "https://twiki.cern.ch/twiki/bin/view/CMS/HCAL",
    )

    assert result == "#12:1"
    assert any("embedding = [0.1, 0.2]" in sql for sql in commands)
    assert any("CREATE EDGE HAS_CHUNK" in sql for sql in commands)


def test_arcadedb_connection_error_is_reported(monkeypatch):
    database = ArcadeDB.__new__(ArcadeDB)
    database.base = "http://localhost:2480"
    database.database = "hcal_ops"
    database.auth = ("root", "password")

    def connection_error(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "post", connection_error)

    with pytest.raises(RuntimeError, match="Cannot connect to ArcadeDB"):
        database.command("SELECT FROM Document")


def test_is_chunk_llm_complete():
    database = ArcadeDB.__new__(ArcadeDB)
    database.query = lambda sql: [{"llm_status": "complete"}]

    assert database.is_chunk_llm_complete("#12:1")


def test_is_chunk_llm_pending_when_status_is_missing():
    database = ArcadeDB.__new__(ArcadeDB)
    database.query = lambda sql: [{"chunk_id": "abc"}]

    assert not database.is_chunk_llm_complete("#12:1")


def test_mark_chunk_llm_complete():
    database = ArcadeDB.__new__(ArcadeDB)
    commands = []
    database.command = commands.append

    database.mark_chunk_llm_complete("#12:1")

    assert commands == [
        "UPDATE #12:1 SET llm_status = 'complete'"
    ]


def test_add_mention_does_not_create_duplicate():
    database = ArcadeDB.__new__(ArcadeDB)
    commands = []
    database.query = lambda sql: [{"@rid": "#20:1"}]
    database.command = commands.append

    database.add_mention("#12:1", "#15:1")

    assert commands == []


def test_add_mention_creates_missing_edge():
    database = ArcadeDB.__new__(ArcadeDB)
    commands = []
    database.query = lambda sql: []
    database.command = commands.append

    database.add_mention("#12:1", "#15:1")

    assert len(commands) == 1
    assert "CREATE EDGE MENTIONS" in commands[0]


def test_add_relationship_does_not_create_duplicate():
    database = ArcadeDB.__new__(ArcadeDB)
    commands = []
    database.query = lambda sql: [{"@rid": "#30:1"}]
    database.command = commands.append

    database.add_relationship(
        "#15:1",
        "#16:1",
        "installed_in",
        0.9,
        "installed in the detector",
        "#12:1",
    )

    assert commands == []


def test_add_relationship_creates_missing_edge():
    database = ArcadeDB.__new__(ArcadeDB)
    commands = []
    database.query = lambda sql: []
    database.command = commands.append

    database.add_relationship(
        "#15:1",
        "#16:1",
        "installed_in",
        0.9,
        "installed in the detector",
        "#12:1",
    )

    assert len(commands) == 1
    assert "CREATE EDGE RELATED_TO" in commands[0]
    assert "predicate = 'installed_in'" in commands[0]


def test_init_schema_creates_full_text_index():
    database = ArcadeDB.__new__(ArcadeDB)
    commands = []
    database.command = commands.append

    database.init_schema(1024)

    assert any(
        "ON Chunk (text) FULL_TEXT" in sql
        for sql in commands
    )
    assert any(
        "EnglishAnalyzer" in sql
        for sql in commands
    )

def test_search_chunks_full_text_uses_index_and_returns_metadata():
    database = ArcadeDB.__new__(ArcadeDB)
    calls = []

    def fake_query(sql):
        calls.append(sql)

        if "SEARCH_INDEX" in sql:
            return [{
                "chunk_rid": "#2:1",
                "chunk_id": "chunk-1",
                "text": "Bad Data Rates for HBHE.CR35-SL08-Fib6",
                "document_url": "https://example.org/summary2026",
                "keyword_score": 2.5,
            }]

        if "FROM Document" in sql:
            return [{"title": "Summary of 2026 issues"}]

        raise AssertionError(f"Unexpected SQL: {sql}")

    database.query = fake_query

    results = database.search_chunks_full_text(
        "bad OR data OR rate",
        limit=10,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk-1"
    assert results[0]["document_title"] == "Summary of 2026 issues"
    assert results[0]["keyword_score"] == 2.5
    assert "SEARCH_INDEX('Chunk[text]'" in calls[0]
    assert "LIMIT 10" in calls[0]
