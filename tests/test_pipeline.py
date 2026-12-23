import pytest

from types import SimpleNamespace

from hcal_kb import pipeline
from hcal_kb.extract import chunk_incident_summary
from hcal_kb.pipeline import _store_chunk_extraction


def test_process_documents_skips_documents_not_in_manifest(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self, settings):
            pass

        def init_schema(self, dimensions):
            pass

    monkeypatch.setattr(pipeline, "ArcadeDB", FakeDatabase)
    monkeypatch.setattr(pipeline, "get_client", lambda settings: object())
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/stale",
                "title": "Stale",
                "content_hash": "old",
                "text": "Must not be processed",
            }
        ]),
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1024,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
    )

    assert pipeline.process_documents(settings, use_llm=False) == 0


def test_process_documents_batches_pending_chunks(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self, settings):
            self.completed = []
            self.next_rid = 1

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            return None

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            rid = f"#2:{self.next_rid}"
            self.next_rid += 1
            return rid

        def is_chunk_llm_complete(self, chunk_rid):
            return chunk_rid in self.completed

        def upsert_entity(self, name, entity_type, description):
            return f"entity-{name}"

        def add_mention(self, chunk_rid, entity_rid):
            pass

        def add_relationship(
            self, source_rid, target_rid, predicate,
            confidence, evidence, chunk_rid
        ):
            pass

        def mark_chunk_llm_complete(self, chunk_rid):
            self.completed.append(chunk_rid)

    fake_database = FakeDatabase(None)
    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(pipeline, "get_client", lambda settings: object())
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Document text",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline, "chunk_text", lambda text, size, overlap: ["one", "two"]
    )
    monkeypatch.setattr(
        pipeline, "embed_texts", lambda client, settings, texts: [
            [0.1], [0.2]
        ]
    )

    batch_calls = []

    def fake_extract_batch(client, settings, chunks):
        batch_calls.append(chunks)
        return {
            record["chunk_id"]: {
                "entities": [],
                "relationships": [],
            }
            for record in chunks
        }

    monkeypatch.setattr(
        pipeline, "extract_entities_batch", fake_extract_batch
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
        llm_batch_size=2,
    )

    assert pipeline.process_documents(settings, use_llm=True) == 1

    assert len(batch_calls) == 1
    assert len(batch_calls[0]) == 2
    assert fake_database.completed == ["#2:1", "#2:2"]


def test_process_documents_reuses_existing_chunks_without_embedding(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self):
            self.insert_calls = []

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            return "#2:existing"

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            self.insert_calls.append({
                "rid": "#2:existing",
                "chunk_id": chunk_id,
                "vector": vector,
            })
            return "#2:existing"

    fake_database = FakeDatabase()

    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(
        pipeline, "get_client", lambda settings: object()
    )
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Document text",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline,
        "chunk_text",
        lambda text, size, overlap: ["existing chunk"],
    )

    def unexpected_embedding_call(client, settings, texts):
        raise AssertionError(
            "Embeddings should not be generated for existing chunks"
        )

    monkeypatch.setattr(
        pipeline, "embed_texts", unexpected_embedding_call
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
    )

    assert pipeline.process_documents(settings, use_llm=False) == 1

    assert len(fake_database.insert_calls) == 1
    assert fake_database.insert_calls[0]["rid"] == "#2:existing"
    assert fake_database.insert_calls[0]["vector"] == []


def test_process_documents_skips_completed_llm_chunks(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self):
            self.marked_complete = []

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            return "#2:already-complete"

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            return "#2:already-complete"

        def is_chunk_llm_complete(self, chunk_rid):
            return True

        def mark_chunk_llm_complete(self, chunk_rid):
            self.marked_complete.append(chunk_rid)

    fake_database = FakeDatabase()

    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(
        pipeline, "get_client", lambda settings: object()
    )
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Document text",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline,
        "chunk_text",
        lambda text, size, overlap: ["already processed"],
    )

    def unexpected_embedding_call(client, settings, texts):
        raise AssertionError(
            "Existing chunks should not be re-embedded"
        )

    def unexpected_extraction_call(client, settings, chunks):
        raise AssertionError(
            "Completed chunks should not be sent to Qwen"
        )

    monkeypatch.setattr(
        pipeline, "embed_texts", unexpected_embedding_call
    )
    monkeypatch.setattr(
        pipeline, "extract_entities_batch",
        unexpected_extraction_call,
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
        llm_batch_size=3,
    )

    assert pipeline.process_documents(settings, use_llm=True) == 1
    assert fake_database.marked_complete == []


def test_process_documents_preserves_checkpoint_on_later_failure(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self):
            self.next_rid = 1
            self.status = {}

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            return None

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            rid = f"#2:{self.next_rid}"
            self.next_rid += 1
            self.status[rid] = "pending"
            return rid

        def is_chunk_llm_complete(self, chunk_rid):
            return self.status[chunk_rid] == "complete"

        def upsert_entity(self, name, entity_type, description):
            return f"entity-{name}"

        def add_mention(self, chunk_rid, entity_rid):
            pass

        def add_relationship(
            self, source_rid, target_rid, predicate,
            confidence, evidence, chunk_rid
        ):
            pass

        def mark_chunk_llm_complete(self, chunk_rid):
            if chunk_rid == "#2:2":
                raise RuntimeError("Simulated database failure")

            self.status[chunk_rid] = "complete"

    fake_database = FakeDatabase()

    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(
        pipeline, "get_client", lambda settings: object()
    )
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Document text",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline,
        "chunk_text",
        lambda text, size, overlap: ["first chunk", "second chunk"],
    )
    monkeypatch.setattr(
        pipeline,
        "embed_texts",
        lambda client, settings, texts: [[0.1], [0.2]],
    )

    extraction_calls = []

    def fake_extract_batch(client, settings, chunks):
        extraction_calls.append(chunks)
        return {
            record["chunk_id"]: {
                "entities": [],
                "relationships": [],
            }
            for record in chunks
        }

    monkeypatch.setattr(
        pipeline, "extract_entities_batch", fake_extract_batch
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
        llm_batch_size=1,
    )

    with pytest.raises(
        RuntimeError, match="Simulated database failure"
    ):
        pipeline.process_documents(settings, use_llm=True)

    assert len(extraction_calls) == 2
    assert fake_database.status == {
        "#2:1": "complete",
        "#2:2": "pending",
    }


def test_process_documents_rerun_reuses_completed_chunk(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self):
            self.chunks = {}
            self.llm_status = {}
            self.embedding_insert_calls = []

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            return self.chunks.get(chunk_id)

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            self.embedding_insert_calls.append(vector)

            if chunk_id in self.chunks:
                return self.chunks[chunk_id]

            rid = f"#2:{len(self.chunks) + 1}"
            self.chunks[chunk_id] = rid
            self.llm_status[rid] = "pending"
            return rid

        def is_chunk_llm_complete(self, chunk_rid):
            return self.llm_status[chunk_rid] == "complete"

        def upsert_entity(self, name, entity_type, description):
            return f"entity-{name}"

        def add_mention(self, chunk_rid, entity_rid):
            pass

        def add_relationship(
            self, source_rid, target_rid, predicate,
            confidence, evidence, chunk_rid
        ):
            pass

        def mark_chunk_llm_complete(self, chunk_rid):
            self.llm_status[chunk_rid] = "complete"

    fake_database = FakeDatabase()

    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(
        pipeline, "get_client", lambda settings: object()
    )
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Document text",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline,
        "chunk_text",
        lambda text, size, overlap: ["one existing chunk"],
    )

    embedding_calls = []

    def fake_embed_texts(client, settings, texts):
        embedding_calls.append(texts)
        return [[0.1]]

    monkeypatch.setattr(
        pipeline, "embed_texts", fake_embed_texts
    )

    extraction_calls = []

    def fake_extract_batch(client, settings, chunks):
        extraction_calls.append(chunks)
        return {
            record["chunk_id"]: {
                "entities": [],
                "relationships": [],
            }
            for record in chunks
        }

    monkeypatch.setattr(
        pipeline, "extract_entities_batch", fake_extract_batch
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
        llm_batch_size=1,
    )

    # First run: create the chunk, embed it, and extract its knowledge.
    first_count = pipeline.process_documents(
        settings, use_llm=True
    )

    assert first_count == 1
    assert len(embedding_calls) == 1
    assert len(extraction_calls) == 1
    assert list(fake_database.llm_status.values()) == ["complete"]

    # Second run: reuse the existing chunk and its completed checkpoint.
    second_count = pipeline.process_documents(
        settings, use_llm=True
    )

    assert second_count == 1

    # No additional embedding or extraction requests were made.
    assert len(embedding_calls) == 1
    assert len(extraction_calls) == 1

    # The existing chunk was passed back to insert_chunk with no new vector.
    assert fake_database.embedding_insert_calls == [[0.1], []]

    # There is still only one chunk, and its LLM status remains complete.
    assert len(fake_database.chunks) == 1
    assert list(fake_database.llm_status.values()) == ["complete"]


def test_process_documents_rerun_retries_pending_chunks(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self):
            self.status = {"#1:1": "pending"}
            self.marked_complete = []

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#2:1"

        def get_chunk_rid(self, chunk_id):
            return "#1:1"

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            return "#1:1"

        def is_chunk_llm_complete(self, chunk_rid):
            return self.status[chunk_rid] == "complete"

        def upsert_entity(self, name, entity_type, description):
            return f"entity-{name}"

        def add_mention(self, chunk_rid, entity_rid):
            pass

        def add_relationship(
            self, source_rid, target_rid, predicate,
            confidence, evidence, chunk_rid
        ):
            pass

        def mark_chunk_llm_complete(self, chunk_rid):
            self.status[chunk_rid] = "complete"
            self.marked_complete.append(chunk_rid)

    fake_database = FakeDatabase()

    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(
        pipeline, "get_client", lambda settings: object()
    )
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Document text",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline,
        "chunk_text",
        lambda text, size, overlap: ["one existing chunk"],
    )

    def unexpected_embedding_call(client, settings, texts):
        raise AssertionError(
            "Embeddings should not be generated for existing chunks"
        )

    monkeypatch.setattr(
        pipeline,
        "embed_texts",
        unexpected_embedding_call
    )

    extraction_calls = []

    def fake_extract_batch(client, settings, chunks):
        extraction_calls.append(chunks)
        return {
            record["chunk_id"]: {
                "entities": [],
                "relationships": [],
            }
            for record in chunks
        }

    monkeypatch.setattr(
        pipeline, "extract_entities_batch", fake_extract_batch
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
        llm_batch_size=1,
    )

    pipeline.process_documents(settings, use_llm=True)

    assert len(extraction_calls) == 1
    assert fake_database.status == {
        "#1:1": "complete"
    }
    assert fake_database.marked_complete == ["#1:1"]


def test_process_documents_recovers_after_interrupted_run(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self):
            self.chunks = {}
            self.status = {}
            self.fail_once = True

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            return self.chunks.get(chunk_id)

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            if chunk_id not in self.chunks:
                rid = f"#2:{len(self.chunks) + 1}"
                self.chunks[chunk_id] = rid
                self.status[rid] = "pending"

            return self.chunks[chunk_id]

        def is_chunk_llm_complete(self, chunk_rid):
            return self.status[chunk_rid] == "complete"

        def upsert_entity(self, name, entity_type, description):
            return f"entity-{name}"

        def add_mention(self, chunk_rid, entity_rid):
            pass

        def add_relationship(
            self, source_rid, target_rid, predicate,
            confidence, evidence, chunk_rid
        ):
            pass

        def mark_chunk_llm_complete(self, chunk_rid):
            # Simulate one temporary database failure.
            if chunk_rid == "#2:2" and self.fail_once:
                self.fail_once = False
                raise RuntimeError("Simulated interruption")

            self.status[chunk_rid] = "complete"

    fake_database = FakeDatabase()

    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(
        pipeline, "get_client", lambda settings: object()
    )
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [
            {"url": "https://twiki.cern.ch/good"}
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Document text",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline,
        "chunk_text",
        lambda text, size, overlap: [
            "first chunk",
            "second chunk",
        ],
    )

    embedding_calls = []

    def fake_embed_texts(client, settings, texts):
        embedding_calls.append(texts)
        return [[0.1], [0.2]]

    monkeypatch.setattr(
        pipeline, "embed_texts", fake_embed_texts
    )

    extraction_calls = []

    def fake_extract_batch(client, settings, chunks):
        extraction_calls.append(
            [record["text"] for record in chunks]
        )
        return {
            record["chunk_id"]: {
                "entities": [],
                "relationships": [],
            }
            for record in chunks
        }

    monkeypatch.setattr(
        pipeline, "extract_entities_batch", fake_extract_batch
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
        llm_batch_size=1,
    )

    # First run: chunk 1 completes, chunk 2 fails at its checkpoint.
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        pipeline.process_documents(settings, use_llm=True)

    assert fake_database.status == {
        "#2:1": "complete",
        "#2:2": "pending",
    }

    assert extraction_calls == [
        ["first chunk"],
        ["second chunk"],
    ]

    # Second run: only the unfinished chunk should be extracted.
    result = pipeline.process_documents(settings, use_llm=True)

    assert result == 1

    assert extraction_calls == [
        ["first chunk"],
        ["second chunk"],
        ["second chunk"],
    ]

    # Both chunks are now complete.
    assert fake_database.status == {
        "#2:1": "complete",
        "#2:2": "complete",
    }

    # Embeddings were generated only during the first run.
    assert len(embedding_calls) == 1

    # No duplicate chunks were created.
    assert len(fake_database.chunks) == 2


def test_process_documents_recovers_after_partial_graph_write(
    monkeypatch, tmp_path
):
    class FakeDatabase:
        def __init__(self):
            self.chunks = {}
            self.status = {}
            self.entities = {}
            self.mentions = set()
            self.relationships = set()
            self.fail_second_mention = True

        def init_schema(self, dimensions):
            pass

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            pass

        def delete_outdated_chunks(self, url, current_chunk_ids):
            return 0

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            return self.chunks.get(chunk_id)

        def insert_chunk(
            self, document_rid, chunk_id, text, vector, url
        ):
            if chunk_id not in self.chunks:
                rid = "#2:1"
                self.chunks[chunk_id] = rid
                self.status[rid] = "pending"
            return self.chunks[chunk_id]

        def is_chunk_llm_complete(self, chunk_rid):
            return self.status[chunk_rid] == "complete"

        def upsert_entity(self, name, entity_type, description):
            key = (name.casefold(), entity_type.casefold())

            if key not in self.entities:
                self.entities[key] = f"entity:{name}"

            return self.entities[key]

        def add_mention(self, chunk_rid, entity_rid):
            # Simulate a database error on the second entity's mention.
            # The first mention has already been persisted.
            if (
                entity_rid == "entity:CMS HCAL"
                and self.fail_second_mention
            ):
                self.fail_second_mention = False
                raise RuntimeError("Simulated failure adding mention")

            self.mentions.add((chunk_rid, entity_rid))

        def add_relationship(
            self, source_rid, target_rid, predicate,
            confidence, evidence, chunk_rid
        ):
            key = (
                source_rid,
                target_rid,
                predicate,
                evidence,
                chunk_rid,
            )
            self.relationships.add(key)

        def mark_chunk_llm_complete(self, chunk_rid):
            self.status[chunk_rid] = "complete"

    fake_database = FakeDatabase()

    monkeypatch.setattr(
        pipeline, "ArcadeDB", lambda settings: fake_database
    )
    monkeypatch.setattr(
        pipeline, "get_client", lambda settings: object()
    )
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": "https://twiki.cern.ch/good"}],
    )
    monkeypatch.setattr(
        pipeline,
        "load_documents",
        lambda directory: iter([
            {
                "url": "https://twiki.cern.ch/good",
                "title": "Good",
                "content_hash": "hash",
                "text": "Server A runs CMS HCAL",
            }
        ]),
    )
    monkeypatch.setattr(
        pipeline,
        "chunk_text",
        lambda text, size, overlap: ["Server A runs CMS HCAL"],
    )

    embedding_calls = []

    def fake_embed_texts(client, settings, texts):
        embedding_calls.append(texts)
        return [[0.1]]

    monkeypatch.setattr(
        pipeline, "embed_texts", fake_embed_texts
    )

    extraction_calls = []

    def fake_extract_batch(client, settings, chunks):
        extraction_calls.append(chunks)

        return {
            record["chunk_id"]: {
                "entities": [
                    {
                        "name": "Server A",
                        "type": "system",
                        "description": "A server",
                    },
                    {
                        "name": "CMS HCAL",
                        "type": "system",
                        "description": "The HCAL system",
                    },
                ],
                "relationships": [
                    {
                        "source": "Server A",
                        "target": "CMS HCAL",
                        "predicate": "runs",
                        "confidence": 0.9,
                        "evidence": "Server A runs CMS HCAL",
                    }
                ],
            }
            for record in chunks
        }

    monkeypatch.setattr(
        pipeline, "extract_entities_batch", fake_extract_batch
    )

    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
        llm_batch_size=1,
    )

    # First run: the first entity and mention are saved, then the
    # simulated failure interrupts the second mention write.
    with pytest.raises(
        RuntimeError, match="Simulated failure adding mention"
    ):
        pipeline.process_documents(settings, use_llm=True)

    assert fake_database.status == {"#2:1": "pending"}
    assert len(fake_database.entities) == 2
    assert len(fake_database.mentions) == 1
    assert len(fake_database.relationships) == 0

    # Second run: the pending chunk is retried. Existing graph data
    # is reused, and the remaining writes are completed.
    pipeline.process_documents(settings, use_llm=True)

    assert fake_database.status == {"#2:1": "complete"}

    # No duplicate entities or mention edges were created.
    assert len(fake_database.entities) == 2
    assert len(fake_database.mentions) == 2

    # The relationship is written once after the retry succeeds.
    assert len(fake_database.relationships) == 1

    # The chunk was extracted twice because its first attempt failed.
    assert len(extraction_calls) == 2

    # The existing chunk was not embedded again on the retry.
    assert len(embedding_calls) == 1


def test_store_chunk_extraction_normalizes_entity_types():
    class FakeDatabase:
        def __init__(self):
            self.upserted_entities = []
            self.mentions = []
    
        def upsert_entity(self, name, entity_type, description):
            self.upserted_entities.append(
                (name, entity_type, description)
            )
            return f"entity-{len(self.upserted_entities)}"
    
        def add_mention(self, chunk_rid, entity_rid):
            self.mentions.append((chunk_rid, entity_rid))

    database = FakeDatabase()

    extracted = {
        "entities": [
            {
                "name": "cmsfoo",
                "type": "dns_alias",
                "description": "Round-robin DNS alias",
            },
            {
                "name": "cmsfoo2[1-4]",
                "type": "hostname-pattern",
                "description": "Range of public head nodes",
            },
            {
                "name": "QIE",
                "type": "software",
                "description": "Example software entity",
            },
        ],
        "relationships": [],
    }

    _store_chunk_extraction(
        database,
        "chunk-1",
        "A test passage",
        extracted,
    )

    assert database.upserted_entities == [
        ("cmsfoo", "DNS Alias", "Round-robin DNS alias"),
        (
            "cmsfoo2[1-4]",
            "Hostname Pattern",
            "Range of public head nodes",
        ),
        ("QIE", "Software", "Example software entity"),
    ]

    assert len(database.mentions) == 3


def test_store_chunk_extraction_uses_private_entity_definition():
    class FakeDatabase:
        def __init__(self):
            self.entities = []
            self.mentions = []

        def upsert_entity(self, name, entity_type, description):
            self.entities.append((name, entity_type, description))
            return f"entity-{len(self.entities)}"

        def add_mention(self, chunk_rid, entity_rid):
            self.mentions.append((chunk_rid, entity_rid))

    database = FakeDatabase()

    known_entities = {
        "cmsfoo": {
            "name": "cmsfoo",
            "type": "DNS Alias",
            "description": "Round-robin alias across four head nodes.",
        }
    }

    extracted = {
        "entities": [
            {
                "name": "cmsfoo",
                "type": "Account",
                "description": "A user account used for SSH.",
            }
        ],
        "relationships": [],
    }

    _store_chunk_extraction(
        database,
        "chunk-1",
        "ssh -Y cmsfoo",
        extracted,
        known_entities,
    )

    assert database.entities == [
        (
            "cmsfoo",
            "DNS Alias",
            "Round-robin alias across four head nodes.",
        )
    ]

    assert database.mentions == [
        ("chunk-1", "entity-1")
    ]


def test_make_chunk_id_is_deterministic():
    first = pipeline._make_chunk_id(
        "https://example.com/doc",
        "document-hash",
        0,
        "First chunk",
    )
    second = pipeline._make_chunk_id(
        "https://example.com/doc",
        "document-hash",
        0,
        "First chunk",
    )

    assert first == second


def test_make_chunk_id_changes_when_chunk_text_changes():
    first = pipeline._make_chunk_id(
        "https://example.com/doc",
        "document-hash",
        0,
        "Old chunk text",
    )
    second = pipeline._make_chunk_id(
        "https://example.com/doc",
        "document-hash",
        0,
        "New chunk text",
    )

    assert first != second


def test_make_chunk_id_distinguishes_identical_chunks_at_different_positions():
    first = pipeline._make_chunk_id(
        "https://example.com/doc",
        "document-hash",
        0,
        "Repeated chunk",
    )
    second = pipeline._make_chunk_id(
        "https://example.com/doc",
        "document-hash",
        1,
        "Repeated chunk",
    )

    assert first != second


@pytest.mark.parametrize(
    "document, expected",
    [
        (
            {
                "title": "Summary of 2026 issues",
                "url": "https://example.com/doc",
            },
            True,
        ),
        (
            {
                "title": "Summary of 2024 issues - HCAL Documentation",
                "url": "https://example.com/doc",
            },
            True,
        ),
        (
            {
                "title": "HCAL operations",
                "url": "https://example.com/doc",
            },
            False,
        ),
        (
            {
                "title": "Other document",
                "url": "https://example.com/summary2026/",
            },
            False,
        ),
    ],
)
def test_is_incident_summary(document, expected):
    assert pipeline.is_incident_summary(document) is expected


@pytest.mark.parametrize(
    "heading, expected",
    [
        ("1st January", "2026-01-01"),
        ("2nd June", "2026-06-02"),
        ("3rd March", "2026-03-03"),
        ("12th February", "2026-02-12"),
        ("  12TH FEBRUARY  ", "2026-02-12"),
        ("31st December", "2026-12-31"),
    ],
)
def test_extract_incident_date_parses_headings(heading, expected):
    document = {"title": "Summary of 2026 issues"}
    chunk = f"Summary of 2026 issues\n\n{heading}\nBad fiber"

    assert pipeline.extract_incident_date(document, chunk) == expected


def test_extract_incident_date_falls_back_to_year_in_chunk():
    chunk = "Summary of 2024 issues\n\n12th February\nBad fiber"

    assert pipeline.extract_incident_date(
        {"title": "HCAL issues summary"}, chunk
    ) == "2024-02-12"


def test_extract_incident_date_prefers_title_year():
    document = {"title": "Summary of 2026 issues - HCAL Documentation"}
    chunk = "12th February\nSame fault as in Summary of 2024 issues"

    assert pipeline.extract_incident_date(
        document, chunk
    ) == "2026-02-12"


def test_extract_incident_date_uses_heading_not_dates_in_prose():
    document = {"title": "Summary of 2026 issues"}
    chunk = (
        "Bad fiber, first seen on 3rd March\n"
        "12th February\n"
        "Fixed on 14th February"
    )

    assert pipeline.extract_incident_date(
        document, chunk
    ) == "2026-02-12"


@pytest.mark.parametrize(
    "title, chunk",
    [
        ("HCAL operations", "12th February\nBad fiber"),
        ("Summary of 2026 issues", "Bad fiber from HBP12"),
        ("Summary of 2026 issues", "30th February\nBad fiber"),
        # 2025 is not a leap year.
        ("Summary of 2025 issues", "29th February\nBad fiber"),
    ],
    ids=["no-year", "no-heading", "impossible-date", "not-leap-year"],
)
def test_extract_incident_date_returns_none(title, chunk):
    assert pipeline.extract_incident_date({"title": title}, chunk) is None


def test_split_incident_keeps_date_on_every_chunk():
    document = {"title": "Summary of 2026 issues"}
    filler = "\n".join(f"Checked link {i}" for i in range(60))
    text = (
        "Summary of 2026 issues\n2nd June\nLong investigation\n"
        f"{filler}\nBad Data Rates for HBHE.CR31-SL04-Fib3"
    )
    chunks = chunk_incident_summary(text, size=400, overlap=50)
    assert len(chunks) > 1

    dates = {
        pipeline.extract_incident_date(document, chunk)
        for chunk in chunks
    }

    assert dates == {"2026-06-02"}
    assert all(len(chunk) <= 400 for chunk in chunks)
    assert "Bad Data Rates" in chunks[-1]


def _run_pipeline_recording_dates(monkeypatch, tmp_path, document, rids):
    """Process one document and return {chunk text: stored date}.

    rids maps a chunk's position to its existing RID, or None if new.
    """
    class FakeDatabase:
        def __init__(self):
            self.texts = {}
            self.dates = {}
            self.lookups = 0

        def init_schema(self, dimensions):
            pass

        def upsert_document(self, document):
            return "#1:1"

        def get_chunk_rid(self, chunk_id):
            rid = rids[self.lookups]
            self.lookups += 1
            return rid

        def insert_chunk(self, document_rid, chunk_id, text, vector, url):
            rid = f"#2:{len(self.texts)}"
            self.texts[rid] = text
            return rid

        def set_chunk_incident_date(self, chunk_rid, incident_date):
            self.dates[chunk_rid] = incident_date

        def delete_outdated_chunks(self, url, current_chunk_ids):
            assert url == document["url"]
            assert len(current_chunk_ids) == len(self.dates)
            return 0

    database = FakeDatabase()
    monkeypatch.setattr(pipeline, "ArcadeDB", lambda settings: database)
    monkeypatch.setattr(pipeline, "get_client", lambda settings: object())
    monkeypatch.setattr(pipeline, "load_known_entities", lambda: {})
    monkeypatch.setattr(
        pipeline,
        "successful_crawl_records",
        lambda database: [{"url": document["url"]}],
    )
    monkeypatch.setattr(
        pipeline, "load_documents", lambda directory: iter([document])
    )
    monkeypatch.setattr(
        pipeline,
        "embed_texts",
        lambda client, settings, texts: [[0.1] for _ in texts],
    )
    settings = SimpleNamespace(
        data_dir=tmp_path,
        embedding_dimensions=1,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
    )

    assert pipeline.process_documents(settings, use_llm=False) == 1

    return {
        database.texts[rid]: date for rid, date in database.dates.items()
    }


@pytest.mark.parametrize(
    "rids",
    [[None, None], ["#2:0", "#2:1"]],
    ids=["new-chunks", "backfill-existing-chunks"],
)
def test_process_documents_stores_incident_dates(
    monkeypatch, tmp_path, rids
):
    stored = _run_pipeline_recording_dates(
        monkeypatch,
        tmp_path,
        {
            "url": "https://example.org/summary2026",
            "title": "Summary of 2026 issues",
            "content_hash": "hash",
            "text": (
                "Summary of 2026 issues\n"
                "11th February\nHFP04 communication loss\n"
                "18th March\nHigh HF deadtime"
            ),
        },
        rids,
    )

    by_date = {date: text for text, date in stored.items()}
    assert set(by_date) == {"2026-02-11", "2026-03-18"}
    assert "HFP04 communication loss" in by_date["2026-02-11"]
    assert "High HF deadtime" in by_date["2026-03-18"]


def test_process_documents_does_not_date_other_documents(
    monkeypatch, tmp_path
):
    stored = _run_pipeline_recording_dates(
        monkeypatch,
        tmp_path,
        {
            "url": "https://example.org/operations",
            "title": "HCAL operations",
            "content_hash": "hash",
            "text": "See Summary of 2026 issues\n12th February\nMeeting",
        },
        [None],
    )

    assert list(stored.values()) == [None]


@pytest.mark.parametrize("size", [3500, 200], ids=["whole", "split"])
@pytest.mark.parametrize("heading", ["Other bad data", "Total lumi lost:"])
def test_year_end_totals_are_not_dated_as_last_incident(heading, size):
    document = {"title": "Summary of 2026 issues"}
    runs = "\n".join(f"Run {number}: 0.5 pb-1" for number in range(20))
    text = (
        "Summary of 2026 issues\n"
        "12th February\nBad Data Rates on one fiber\n"
        "2nd June\nCrate communication issue\nLumi lost:\nNone\n"
        "Other bad data in this fill was checked\n"
        f"{heading}\nBad Data Rate\n{runs}"
    )
    chunks = chunk_incident_summary(text, size=size, overlap=20)
    dates = [
        pipeline.extract_incident_date(document, chunk) for chunk in chunks
    ]

    assert dates[:2] == ["2026-02-12", "2026-06-02"]
    assert set(dates[2:]) == {None}
    # Similar words inside an incident do not end it.
    assert chunks[1].endswith("Other bad data in this fill was checked")
    # Nothing is dropped, and the year is kept for context.
    assert "Run 19: 0.5 pb-1" in chunks[-1]
    assert all("Summary of 2026 issues" in chunk for chunk in chunks)
