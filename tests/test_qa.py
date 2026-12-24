from types import SimpleNamespace

import pytest

from hcal_kb.qa import _no_incident_note, answer_question
from hcal_kb.temporal import TemporalQuestion


class FakeChatCompletions:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.answer)
                )
            ]
        )


class FakeClient:
    def __init__(self, answer):
        self.chat = SimpleNamespace(
            completions=FakeChatCompletions(answer)
        )
        self.embeddings = SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                data=[
                    SimpleNamespace(embedding=[0.1, 0.2, 0.3])
                ]
            )
        )


class FakeDatabase:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search_chunks(self, vector, limit):
        self.calls.append(("vector", vector, limit))
        return self.results

    def search_chunks_full_text(self, query, limit):
        self.calls.append(("keyword", query, limit))
        return []


def test_answer_question_uses_retrieved_sources():
    client = FakeClient(
        "Copy the properties file into your home directory. [S1]"
    )

    database = FakeDatabase([
        {
            "chunk_id": "chunk-1",
            "text": "Copy RSMANAGER.properties into your home directory.",
            "document_title": "RSManager instructions",
            "document_url": "https://example.org/rsmanager",
            "distance": 0.12,
        }
    ])

    settings = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimensions=3,
        chat_model="test-chat-model",
    )

    result = answer_question(
        settings,
        "How do I prepare the RSManager properties file?",
        client=client,
        database=database,
    )

    assert result["question"] == (
        "How do I prepare the RSManager properties file?"
    )

    assert result["answer"].endswith("[S1]")

    assert len(result["sources"]) == 1
    assert result["sources"][0]["source_id"] == "S1"
    assert result["sources"][0]["document_title"] == (
        "RSManager instructions"
    )

    chat_call = client.chat.completions.calls[0]

    assert chat_call["model"] == "test-chat-model"
    assert chat_call["temperature"] == 0

    assert "Copy RSMANAGER.properties" in (
        chat_call["messages"][1]["content"]
    )

    assert database.calls == [
        ("vector", [0.1, 0.2, 0.3], 20),
        (
            "keyword",
            "prepare OR rsmanager OR properties OR file",
            20,
        ),
        (
            "keyword",
            "prepare AND rsmanager AND properties",
            20,
        ),
        (
            "keyword",
            '"prepare rsmanager properties" OR "rsmanager properties file"',
            20,
        ),
    ]


def test_answer_question_returns_message_when_no_results():
    client = FakeClient("This should not be called.")

    database = FakeDatabase([])

    settings = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimensions=3,
        chat_model="test-chat-model",
    )

    result = answer_question(
        settings,
        "How do I access RSManager?",
        client=client,
        database=database,
    )

    assert result["sources"] == []
    assert "could not find relevant documentation" in (
        result["answer"]
    )

    assert client.chat.completions.calls == []


def test_answer_question_rejects_empty_question():
    settings = SimpleNamespace()

    with pytest.raises(ValueError, match="must not be empty"):
        answer_question(
            settings,
            "  ",
            client=object(),
            database=object(),
        )


def test_answer_question_rejects_empty_llm_response():
    client = FakeClient("")

    database = FakeDatabase([
        {
            "chunk_id": "chunk-1",
            "text": "Some source text.",
            "document_title": "Test document",
            "document_url": "https://example.org/test",
            "distance": 0.1,
        }
    ])

    settings = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimensions=3,
        chat_model="test-chat-model",
    )

    with pytest.raises(ValueError, match="empty"):
        answer_question(
            settings,
            "A question",
            client=client,
            database=database,
        )


class FakeTemporalDatabase(FakeDatabase):
    def __init__(self, incidents, results=(), undated=()):
        super().__init__(list(results))
        self.incidents = incidents
        self.undated = list(undated)

    def incident_years(self):
        return [2024, 2025, 2026]

    def search_undated_incident_text(self, query):
        self.calls.append(("undated", query))
        return self.undated

    def search_incidents_full_text(self, query, **kwargs):
        self.calls.append(("incidents", query, kwargs))
        return self.incidents


def _chunk(index, incident_date=None):
    return {
        "chunk_id": f"chunk-{index}",
        "text": f"Passage {index}",
        "document_title": "Summary of 2026 issues",
        "document_url": "https://example.org/summary2026",
        "incident_date": incident_date,
    }


TEMPORAL_SETTINGS = SimpleNamespace(
    embedding_model="test-model",
    embedding_dimensions=3,
    chat_model="test-chat-model",
)


def test_answer_question_uses_dated_incidents_for_temporal_question():
    client = FakeClient("On 2026-02-12 [S1]")
    database = FakeTemporalDatabase([
        _chunk(1, "2026-02-12"),
        _chunk(2, "2025-10-14"),
        _chunk(3, "2025-05-03"),
    ])

    result = answer_question(
        TEMPORAL_SETTINGS,
        "When was the last bad data rate since 2025?",
        limit=2,
        client=client,
        database=database,
    )

    assert result["retrieval"] == "incidents"
    assert [item["incident_date"] for item in result["sources"]] == [
        "2026-02-12", "2025-10-14",
    ]

    # The general search is not used at all.
    assert [call[0] for call in database.calls] == ["incidents", "undated"]
    method, query, options = database.calls[0]
    assert (method, query) == ("incidents", '"bad data rate"')
    assert options["start_date"] == "2025-01-01"
    assert options["newest_first"] is True

    prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Incident date: 2026-02-12" in prompt
    assert "newest first" in prompt
    assert "3 different dates, from 2025-05-03 to 2026-02-12" in prompt
    assert "2 of 3 matching passages" in prompt
    assert "ndated" not in prompt


def test_answer_question_falls_back_when_no_incident_matches():
    client = FakeClient("The sources do not say.")
    database = FakeTemporalDatabase([], results=[_chunk(1)])

    result = answer_question(
        TEMPORAL_SETTINGS,
        "When was the last bad data rate?",
        client=client,
        database=database,
    )

    assert result["retrieval"] == "general"
    assert result["sources"][0]["chunk_id"] == "chunk-1"
    prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "records for 2024, 2025, 2026 were searched" in prompt


def test_answer_question_adds_undated_lists_after_dated_incidents():
    client = FakeClient("On 2026-02-12 [S1]. Also run 403775 [S2].")
    database = FakeTemporalDatabase(
        [_chunk(1, "2026-02-12"), _chunk(2, "2025-10-14")],
        undated=[_chunk(3)],
    )

    result = answer_question(
        TEMPORAL_SETTINGS,
        "When was the last bad data rate?",
        limit=1,
        client=client,
        database=database,
    )

    assert [
        (item["chunk_id"], item["incident_date"], item["undated_year"])
        for item in result["sources"]
    ] == [("chunk-1", "2026-02-12", None), ("chunk-3", None, 2026)]

    prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Undated: list covering all of 2026" in prompt
    assert "Never give these runs a date" in prompt


def test_answer_question_uses_undated_lists_alone():
    client = FakeClient("Listed without a date [S1].")
    database = FakeTemporalDatabase([], undated=[_chunk(1)])

    result = answer_question(
        TEMPORAL_SETTINGS,
        "When was the last bad CapID?",
        client=client,
        database=database,
    )

    assert result["retrieval"] == "incidents"
    assert result["sources"][0]["undated_year"] == 2026
    prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "records for 2024, 2025, 2026 were searched" in prompt


class FakeTableDatabase(FakeTemporalDatabase):
    """Finds two pages with tables, of which only chunk-9 has years."""

    def search_chunks_full_text(self, query, limit=20):
        if query.startswith('"table rows"'):
            return [
                {**_chunk(8), "text": "Limits: 3 table rows BV limits"},
                {
                    **_chunk(9),
                    "text": "2024: 40 table rows 2025: 51 table rows BV",
                },
            ]
        return super().search_chunks_full_text(query, limit)


def test_count_question_puts_table_counts_first():
    client = FakeClient("51 [S1]")

    result = answer_question(
        TEMPORAL_SETTINGS,
        "How many wrong bias voltage issues did we have in 2025?",
        client=client,
        database=FakeTableDatabase([_chunk(1, "2025-05-03"), _chunk(9, "2025-05-01")]),
    )

    assert result["retrieval"] == "incidents+tables"
    # Not repeated, although the incident search also returned it.
    assert [item["chunk_id"] for item in result["sources"]] == [
        "chunk-9", "chunk-1",
    ]
    prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Summary of 2026 issues: 51 rows for 2025" in prompt
    assert "40 rows" not in prompt


@pytest.mark.parametrize(
    "question",
    [
        "How many channels does HBHE have?",
        "What was the last bad data rate in 2025?",
        "How many bad data rate issues were there in the past 400 days?",
    ],
)
def test_other_questions_do_not_use_table_counts(question):
    result = answer_question(
        TEMPORAL_SETTINGS,
        question,
        client=FakeClient("2025-05-03 [S1]"),
        database=FakeTableDatabase([_chunk(1, "2025-05-03")]),
    )

    assert "tables" not in result["retrieval"]
    assert "chunk-9" not in [
        item["chunk_id"] for item in result["sources"]
    ]


@pytest.mark.parametrize(
    "question, expected",
    [
        # Run 3 began in 2022, but these records only begin in 2024.
        (
            "When did we have an HPD noise issue in Run 3?",
            "records for 2024, 2025, 2026 were searched and none matched",
        ),
        (
            "Was there an HPD noise issue in 2025?",
            "records for 2025 were searched and none matched",
        ),
        (
            "When did we have an HPD noise issue in Run 1?",
            "There are no incident records for the period",
        ),
    ],
)
def test_prompt_says_which_records_were_searched(question, expected):
    client = FakeClient("None recorded.")

    answer_question(
        TEMPORAL_SETTINGS,
        question,
        client=client,
        database=FakeTemporalDatabase([], results=[_chunk(1)]),
    )

    prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert expected in prompt


def test_note_does_not_claim_a_whole_year_for_part_of_it():
    note = _no_incident_note(
        TemporalQuestion("bad fiber", start_date="2026-12-14"), [2025, 2026]
    )

    assert "records for the period from 2026-12-14 were searched" in note
    assert "2025" not in note
