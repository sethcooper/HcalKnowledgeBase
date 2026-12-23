import json
from types import SimpleNamespace

import pytest

from hcal_kb.extract import (
    chunk_incident_summary,
    extract_entities_batch,
)


class FakeChatCompletions:
    """Capture chat-completion requests and return a fixed response."""

    def __init__(self, content):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content)
                )
            ]
        )


class FakeClient:
    def __init__(self, content):
        self.chat = SimpleNamespace(
            completions=FakeChatCompletions(content)
        )


def make_result(entities=None, relationships=None):
    """Build one extraction result in the model's expected format."""
    return {
        "entities": entities if entities is not None else [],
        "relationships": (
            relationships if relationships is not None else []
        ),
    }


def make_settings():
    return SimpleNamespace(chat_model="test-model")


def test_extract_entities_batch_maps_one_result_to_input_id():
    content = json.dumps({
        "results": [
            make_result(
                entities=[
                    {
                        "name": "HCAL",
                        "type": "system",
                        "description": "Hadron Calorimeter",
                    }
                ]
            )
        ]
    })
    client = FakeClient(content)

    results = extract_entities_batch(
        client,
        make_settings(),
        [{"chunk_id": "chunk-1", "text": "HCAL passage"}],
    )

    assert list(results) == ["chunk-1"]
    assert results["chunk-1"]["entities"][0]["name"] == "HCAL"
    assert results["chunk-1"]["relationships"] == []
    assert len(client.chat.completions.calls) == 1


def test_extract_entities_batch_maps_multiple_results_by_position():
    content = json.dumps({
        "results": [
            make_result(
                entities=[{"name": "HCAL", "type": "system"}]
            ),
            make_result(
                entities=[{"name": "QIE", "type": "electronics"}]
            ),
            make_result(
                relationships=[
                    {
                        "source": "QIE",
                        "predicate": "digitises",
                        "target": "signal",
                        "confidence": 0.9,
                        "evidence": "QIE digitises the signal",
                    }
                ]
            ),
        ]
    })
    client = FakeClient(content)

    chunks = [
        {"chunk_id": "chunk-A", "text": "First passage"},
        {"chunk_id": "chunk-B", "text": "Second passage"},
        {"chunk_id": "chunk-C", "text": "Third passage"},
    ]

    results = extract_entities_batch(
        client,
        make_settings(),
        chunks,
    )

    assert list(results) == ["chunk-A", "chunk-B", "chunk-C"]
    assert results["chunk-A"]["entities"][0]["name"] == "HCAL"
    assert results["chunk-B"]["entities"][0]["name"] == "QIE"
    assert results["chunk-C"]["entities"] == []
    assert (
        results["chunk-C"]["relationships"][0]["predicate"]
        == "digitises"
    )


def test_extract_entities_batch_does_not_send_chunk_ids_to_model():
    client = FakeClient(json.dumps({
        "results": [make_result()],
    }))

    extract_entities_batch(
        client,
        make_settings(),
        [{"chunk_id": "private-chunk-id", "text": "A passage"}],
    )

    call = client.chat.completions.calls[0]
    submitted_payload = json.loads(call["messages"][1]["content"])

    assert "private-chunk-id" not in json.dumps(submitted_payload)
    assert submitted_payload == {"passages": [{"text": "A passage"}]}


@pytest.mark.parametrize("result_count", [0, 1, 3])
def test_extract_entities_batch_rejects_wrong_result_count(result_count):
    content = json.dumps({
        "results": [make_result() for _ in range(result_count)],
    })
    client = FakeClient(content)

    chunks = [
        {"chunk_id": "chunk-1", "text": "First passage"},
        {"chunk_id": "chunk-2", "text": "Second passage"},
    ]

    with pytest.raises(ValueError, match="results for 2 passages"):
        extract_entities_batch(client, make_settings(), chunks)


def test_extract_entities_batch_rejects_invalid_result_object():
    client = FakeClient(json.dumps({
        "results": ["not an object"],
    }))

    with pytest.raises(ValueError, match="Invalid extraction result"):
        extract_entities_batch(
            client,
            make_settings(),
            [{"chunk_id": "chunk-1", "text": "A passage"}],
        )


def test_extract_entities_batch_rejects_invalid_entities():
    client = FakeClient(json.dumps({
        "results": [
            {
                "entities": "not a list",
                "relationships": [],
            }
        ],
    }))

    with pytest.raises(ValueError, match="Invalid entities list"):
        extract_entities_batch(
            client,
            make_settings(),
            [{"chunk_id": "chunk-1", "text": "A passage"}],
        )


def test_extract_entities_batch_rejects_invalid_relationships():
    client = FakeClient(json.dumps({
        "results": [
            {
                "entities": [],
                "relationships": "not a list",
            }
        ],
    }))

    with pytest.raises(ValueError, match="Invalid relationships list"):
        extract_entities_batch(
            client,
            make_settings(),
            [{"chunk_id": "chunk-1", "text": "A passage"}],
        )


def test_extract_entities_batch_rejects_non_object_entity():
    client = FakeClient(json.dumps({
        "results": [
            {
                "entities": ["not an object"],
                "relationships": [],
            }
        ],
    }))

    with pytest.raises(ValueError, match="Invalid entity object"):
        extract_entities_batch(
            client,
            make_settings(),
            [{"chunk_id": "chunk-1", "text": "A passage"}],
        )


def test_extract_entities_batch_rejects_non_object_relationship():
    client = FakeClient(json.dumps({
        "results": [
            {
                "entities": [],
                "relationships": ["not an object"],
            }
        ],
    }))

    with pytest.raises(
        ValueError,
        match="Invalid relationship object",
    ):
        extract_entities_batch(
            client,
            make_settings(),
            [{"chunk_id": "chunk-1", "text": "A passage"}],
        )


def test_extract_entities_batch_rejects_duplicate_input_ids():
    client = FakeClient("{}")

    with pytest.raises(ValueError, match="duplicate chunk IDs"):
        extract_entities_batch(
            client,
            make_settings(),
            [
                {"chunk_id": "chunk-1", "text": "First passage"},
                {"chunk_id": "chunk-1", "text": "Second passage"},
            ],
        )

    # The input is rejected before making a request.
    assert client.chat.completions.calls == []


def test_extract_entities_batch_rejects_invalid_json():
    client = FakeClient("This is not valid JSON")

    with pytest.raises(json.JSONDecodeError):
        extract_entities_batch(
            client,
            make_settings(),
            [{"chunk_id": "chunk-1", "text": "A passage"}],
        )


def test_extract_entities_single_response_mapped_to_correct_chunk_id():
    content = json.dumps(
        make_result(
            entities=[{"name": "QIE", "type": "electronics"}]
        )
    )
    client = FakeClient(content)

    chunks = [
        {"chunk_id": "chunk-A", "text": "First passage"},
    ]

    results = extract_entities_batch(
        client,
        make_settings(),
        chunks,
    )

    assert list(results) == ["chunk-A"]
    assert results["chunk-A"]["entities"][0]["name"] == "QIE"
    assert results["chunk-A"]["relationships"] == []


def test_extract_entities_single_response_rejects_multiple_results():
    content = json.dumps({
        "results": [
            make_result(
                entities=[{"name": "QIE", "type": "electronics"}]
            ),
            make_result(
                entities=[{"name": "HCAL", "type": "system"}]
            ),
        ]
    })
    client = FakeClient(content)

    with pytest.raises(
        ValueError,
        match="results for 1 passages",
    ):
        extract_entities_batch(
            client,
            make_settings(),
            [{"chunk_id": "chunk-A", "text": "A passage"}],
        )


def test_extract_entities_batch_includes_hostname_range_rules():
    client = FakeClient(json.dumps({
        "results": [
            make_result(
                entities=[
                    {
                        "name": "cmsfoo",
                        "type": "Alias",
                        "description": (
                            "Round-robin alias for the public head nodes"
                        ),
                    }
                ]
            )
        ]
    }))

    passage = (
        "There are currently four public head nodes. "
        "They are aliased as cmsfoo2[1-4]. "
        "It is recommended that people use the alias cmsfoo, "
        "which is a round robin alias across all four head nodes."
    )

    results = extract_entities_batch(
        client,
        make_settings(),
        [{"chunk_id": "hostname-test", "text": passage}],
    )

    # Check that the batch prompt contains the hostname guidance.
    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]

    assert "hostname patterns/ranges" in system_prompt
    assert "Do not simplify a hostname pattern" in system_prompt
    assert "Do not assume an alias and the hosts behind it are the same entity" in system_prompt

    # Check the expected extraction result.
    entities = results["hostname-test"]["entities"]
    names = [entity["name"] for entity in entities]

    assert "cmsfoo" in names
    assert "cmsfoo2[1-4]" not in names
    assert "Entity-type naming rules:" in system_prompt
    assert "DNS Alias" in system_prompt
    assert "Hostname Pattern" in system_prompt
    assert "Match the spelling and capitalization shown above." in system_prompt


def test_chunk_incident_summary_keeps_incidents_separate():
    text = """Summary of 2026 issues
11th February
HFP04 QIE14 communication loss
Symptoms:
ngCCMServer communication error flags
Solution:
Restart HF ngCCM server

12th February
Bad fiber from HBP12
Symptoms:
Invalid Words and Bad Data Rates for HBHE.CR35-SL08-Fib6
Solution:
Mask the fiber

18th March
High HF deadtime
Symptoms:
HF reported to have high deadtime
Solution:
No problem with HCAL
"""

    chunks = chunk_incident_summary(
        text,
        size=3500,
        overlap=300,
    )

    assert len(chunks) == 3

    assert "Summary of 2026 issues" in chunks[0]
    assert "11th February" in chunks[0]
    assert "HFP04 QIE14 communication loss" in chunks[0]

    assert "Summary of 2026 issues" in chunks[1]
    assert "12th February" in chunks[1]
    assert "Bad fiber from HBP12" in chunks[1]
    assert "Bad Data Rates" in chunks[1]

    assert "Summary of 2026 issues" in chunks[2]
    assert "18th March" in chunks[2]
    assert "High HF deadtime" in chunks[2]

    # Each incident should appear in exactly one chunk.
    assert sum("Bad fiber from HBP12" in chunk for chunk in chunks) == 1
    assert sum("High HF deadtime" in chunk for chunk in chunks) == 1
