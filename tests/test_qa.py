from types import SimpleNamespace

import pytest

from hcal_kb.qa import answer_question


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
    def __init__(self, incidents, results=()):
        super().__init__(list(results))
        self.incidents = incidents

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
    assert len(database.calls) == 1
    method, query, options = database.calls[0]
    assert (method, query) == ("incidents", '"bad data rate"')
    assert options["start_date"] == "2025-01-01"
    assert options["newest_first"] is True

    prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Incident date: 2026-02-12" in prompt
    assert "newest first" in prompt
    assert "3 different dates, from 2025-05-03 to 2026-02-12" in prompt
    assert "2 of 3 matching passages" in prompt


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
    assert "No dated incident matched" in prompt
