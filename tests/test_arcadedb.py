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
