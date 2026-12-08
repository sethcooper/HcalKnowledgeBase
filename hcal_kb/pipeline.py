import hashlib
import logging

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import (
    chunk_text,
    embed_texts,
    extract_entities,
    get_client,
    load_documents,
)
from hcal_kb.prepare import successful_crawl_records

LOGGER = logging.getLogger(__name__)


def process_documents(settings, use_llm=True):
    client = get_client(settings)
    database = ArcadeDB(settings)
    database.init_schema(settings.embedding_dimensions)

    successful_urls = {
        str(record.get("url", "")).strip()
        for record in successful_crawl_records(database)
        if record.get("url")
    }

    processed = 0

    for document in load_documents(settings.data_dir / "processed"):
        url = str(document.get("url", "")).strip()

        # Never process a stale or manually placed JSON file unless its
        # URL is present in the successful crawl manifest.
        if url not in successful_urls:
            LOGGER.info("Skipping document not in successful crawl manifest: %s", url)
            continue

        required = ("url", "title", "content_hash", "text")
        if any(not document.get(key) for key in required):
            LOGGER.warning("Skipping incomplete processed document: %s", url)
            continue

        document_rid = database.upsert_document(document)
        chunks = chunk_text(
            document["text"],
            settings.chunk_size_chars,
            settings.chunk_overlap_chars,
        )
        if not chunks:
            LOGGER.warning("No text chunks generated for %s", url)
            continue

        chunk_records = []
        missing_chunks = []

        for index, chunk in enumerate(chunks):
            chunk_id = hashlib.sha256(
                f"{url}:{document['content_hash']}:{index}".encode("utf-8")
            ).hexdigest()

            chunk_rid = database.get_chunk_rid(chunk_id)

            chunk_records.append({
                "chunk_id": chunk_id,
                "text": chunk,
                "rid": chunk_rid,
            })

            if chunk_rid is None:
                missing_chunks.append(chunk)

        vectors = embed_texts(client, settings, missing_chunks)

        if len(vectors) != len(missing_chunks):
            raise ValueError(
                "Embedding service returned a different number of vectors "
                "than input chunks"
            )

        vector_index = 0

        for record in chunk_records:
            if record["rid"] is None:
                record["rid"] = database.insert_chunk(
                    document_rid,
                    record["chunk_id"],
                    record["text"],
                    vectors[vector_index],
                    url,
                )
                vector_index += 1
            else:
                # Also repair a missing HAS_CHUNK edge for existing chunks.
                record["rid"] = database.insert_chunk(
                    document_rid,
                    record["chunk_id"],
                    record["text"],
                    [],
                    url,
                )

        for record in chunk_records:
            chunk = record["text"]
            chunk_rid = record["rid"]

            if not use_llm:
                continue

            if database.is_chunk_llm_complete(chunk_rid):
                LOGGER.info(
                    "Skipping completed LLM extraction for chunk %s",
                    chunk_rid,
                )
                continue

            LOGGER.info(
                "Extracting entities and relationships for chunk %s",
                chunk_rid,
            )

            extracted = extract_entities(client, settings, chunk)
            entity_rids = {}

            for entity in extracted.get("entities", []):
                name = str(entity.get("name", "")).strip()
                entity_type = str(entity.get("type", "unknown")).strip()
                if not name:
                    continue

                entity_rid = database.upsert_entity(
                    name,
                    entity_type,
                    str(entity.get("description", "")),
                )
                entity_rids[name.casefold()] = entity_rid
                database.add_mention(chunk_rid, entity_rid)

            for relation in extracted.get("relationships", []):
                source = str(relation.get("source", "")).casefold()
                target = str(relation.get("target", "")).casefold()
                if source not in entity_rids or target not in entity_rids:
                    continue

                evidence = str(relation.get("evidence", ""))
                if evidence and evidence not in chunk:
                    LOGGER.warning(
                        "Ignoring relationship with non-local evidence"
                    )
                    continue

                confidence = max(
                    0.0, min(1.0, float(relation.get("confidence", 0.5)))
                )
                database.add_relationship(
                    entity_rids[source],
                    entity_rids[target],
                    str(relation.get("predicate", "related_to")),
                    confidence,
                    evidence,
                    chunk_rid,
                )

            database.mark_chunk_llm_complete(chunk_rid)

        processed += 1
        LOGGER.info("Processed %s", url)

    return processed
