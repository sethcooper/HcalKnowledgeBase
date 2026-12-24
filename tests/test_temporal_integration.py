"""Temporal retrieval against a real ArcadeDB server.

Fakes cannot show whether a query finds the right incident, so these tests
run the pipeline and the search SQL for real. Only embeddings are faked.
All incidents below are invented.

The server and login come from the usual ARCADEDB_* settings in .env.
ARCADEDB_DATABASE is never touched: each test creates its own temporary
hcal_kb_test_* database, so invented incidents cannot reach real data, and
drops it afterwards. The tests are skipped if the server is not running or
the account may not create databases.
"""

import hashlib
import uuid
from dataclasses import replace

import httpx
import pytest

from hcal_kb import pipeline
from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.config import load_settings
from hcal_kb.retrieval import search_incidents, search_undated_incidents


INCIDENTS_2025 = """Summary of 2025 issues
3rd May
Bad fiber on HBM09
Symptoms:
Bad Data Rates for HBHE.CR30-SL02-Fib1
14th October
Bad optical link
Symptoms:
Invalid Words and Bad Data Rates for HBHE.CR20-SL03-Fib2"""

# The two newest incidents share words with the question ("error", "data",
# "rate", "HCAL") but are not bad-data-rate incidents. The year-end totals
# mention bad data rates but do not belong to the last incident.
INCIDENTS_2026 = """Summary of 2026 issues
12th February
Bad fiber from HBP12
Symptoms:
Invalid Words and Bad Data Rates for HBHE.CR35-SL08-Fib6
20th August
HF server error
Symptoms:
ngCCMServer communication error flags
9th November
DQM histograms empty
Symptoms:
No data in the HCAL DQM plots, trigger rate normal
Other bad data
Bad Data Rate
Run 123456: 0.5 pb-1"""


def _document(year, text):
    return {
        "url": f"https://example.org/summary{year}",
        "title": f"Summary of {year} issues",
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "text": text,
    }


def _process(settings, documents):
    """Run the real pipeline over documents, faking only external inputs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "get_client", lambda settings: object())
        patch.setattr(pipeline, "load_known_entities", lambda: {})
        patch.setattr(
            pipeline,
            "successful_crawl_records",
            lambda database: [{"url": item["url"]} for item in documents],
        )
        patch.setattr(
            pipeline, "load_documents", lambda directory: iter(documents)
        )
        patch.setattr(
            pipeline,
            "embed_texts",
            lambda client, settings, texts: [[1.0, 0.0] for _ in texts],
        )
        pipeline.process_documents(settings, use_llm=False)


def _server_command(configured, command):
    return httpx.post(
        f"{configured.arcadedb_url}/api/v1/server",
        auth=(configured.arcadedb_user, configured.arcadedb_password),
        json={"command": command},
        timeout=60,
    )


@pytest.fixture(scope="session")
def server():
    """Return the configured settings, or skip if the server is unusable.

    This logs in once per run: ArcadeDB locks an account after repeated
    failed logins, so a wrong password must not be retried by every test.
    """
    configured = load_settings()

    try:
        response = _server_command(configured, "list databases")
    except httpx.TransportError:
        pytest.skip(f"ArcadeDB is not running at {configured.arcadedb_url}")

    if response.status_code in (401, 403, 429):
        pytest.skip(
            "ArcadeDB refused the login: check ARCADEDB_USER and "
            "ARCADEDB_PASSWORD in .env"
        )
    response.raise_for_status()

    return configured


@pytest.fixture
def settings(server, tmp_path):
    name = f"hcal_kb_test_{uuid.uuid4().hex[:12]}"
    response = _server_command(server, f"create database {name}")

    if response.status_code == 403:
        pytest.skip("This ArcadeDB account may not create databases")
    response.raise_for_status()

    try:
        yield replace(
            server,
            arcadedb_database=name,
            embedding_dimensions=2,
            chunk_size_chars=1000,
            chunk_overlap_chars=100,
            data_dir=tmp_path,
        )
    finally:
        _server_command(
            server, f"drop database {name}"
        ).raise_for_status()


@pytest.fixture
def incidents(settings):
    _process(settings, [
        _document(2025, INCIDENTS_2025),
        _document(2026, INCIDENTS_2026),
    ])
    return settings


def _dates(results):
    return [item["incident_date"] for item in results]


def test_matching_incidents_are_newest_first_across_years(incidents):
    results = ArcadeDB(incidents).search_incidents_full_text(
        '"bad data rate"'
    )

    # Also shows that the analyzer matches "rate" to "Rates".
    assert _dates(results) == ["2026-02-12", "2025-10-14", "2025-05-03"]
    assert results[0]["document_title"] == "Summary of 2026 issues"


def test_date_range_is_inclusive(incidents):
    results = ArcadeDB(incidents).search_incidents_full_text(
        '"bad data rate"',
        start_date="2025-05-03",
        end_date="2025-10-14",
    )

    assert _dates(results) == ["2025-10-14", "2025-05-03"]


def test_last_occurrence_question_finds_newest_matching_incident(incidents):
    questions = [
        "When was the last time a bad data rate error occurred in CMS HCAL?",
        "When was the most recent bad data rate error?",
        "What is the latest bad data rate issue?",
        "When did HCAL last see bad data rates?",
    ]

    newest = {
        question: search_incidents(incidents, question)[0]["incident_date"]
        for question in questions
    }

    assert newest == dict.fromkeys(questions, "2026-02-12")


def test_reprocessing_an_edited_page_does_not_duplicate_incidents(
    incidents
):
    edited = INCIDENTS_2026.replace(
        "Other bad data", "20th December\nPower supply trip\nOther bad data"
    )
    _process(incidents, [_document(2026, edited)])

    results = ArcadeDB(incidents).search_incidents_full_text(
        '"bad data rate"', start_date="2026-01-01"
    )

    assert _dates(results) == ["2026-02-12"]


def test_removing_outdated_chunks_removes_their_graph_data(incidents):
    database = ArcadeDB(incidents)
    url = "https://example.org/summary2026"
    rows = database.query(
        "SELECT @rid AS rid, chunk_id FROM Chunk "
        f"WHERE document_url = '{url}' ORDER BY incident_date"
    )
    entities = [
        database.upsert_entity(name, "Hardware", "") for name in ("A", "B")
    ]
    for row in rows[:2]:
        database.add_mention(row["rid"], entities[0])
        database.add_relationship(
            *entities, "linked_to", 0.9, "evidence", row["rid"]
        )

    kept = [row["chunk_id"] for row in rows[1:]]
    assert database.delete_outdated_chunks(url, kept) == 1

    def count(record_type):
        return database.query(
            f"SELECT count(*) AS total FROM {record_type}"
        )[0]["total"]

    # Two 2025 chunks are untouched; one of four 2026 chunks is gone.
    assert count("Chunk") == count("HAS_CHUNK") == 5
    assert count("MENTIONS") == count("RELATED_TO") == 1


def test_undated_lists_are_found_separately(incidents):
    # An undated page without incidents must not be mistaken for a list.
    _process(incidents, [{
        "url": "https://example.org/operations",
        "title": "HCAL operations",
        "content_hash": "hash",
        "text": "What to do about a bad data rate",
    }])

    results = search_undated_incidents(
        incidents, "When was the last bad data rate error?"
    )

    assert len(results) == 1
    assert results[0]["undated_year"] == 2026
    assert "Run 123456" in results[0]["text"]
    assert "20th August" not in results[0]["text"]

    assert search_undated_incidents(
        incidents, "last bad data rate", end_date="2025-12-31"
    ) == []


def test_documentation_only_leaves_out_dated_incidents(incidents):
    _process(incidents, [{
        "url": "https://example.org/issues",
        "title": "Typical issues",
        "content_hash": "hash",
        "text": "Bad data rate: mask the fiber",
    }])
    database = ArcadeDB(incidents)

    for results in (
        database.search_chunks([1.0, 0.0], 50, documentation_only=True),
        database.search_chunks_full_text(
            "bad AND data AND rate", 50, documentation_only=True
        ),
    ):
        # The year-end totals have no date, so they count as documentation.
        assert {item["document_url"] for item in results} == {
            "https://example.org/issues", "https://example.org/summary2026",
        }
        assert not any(item.get("incident_date") for item in results)
        assert all(item["chunk_id"] for item in results)


def test_incident_years(incidents):
    assert ArcadeDB(incidents).incident_years() == [2025, 2026]
