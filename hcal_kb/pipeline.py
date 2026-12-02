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

LOGGER = logging.getLogger(__name__)


def process_documents(settings, use_llm=True):
    client = get_client(settings)
    database = ArcadeDB(settings)
    database.init_schema(settings.embedding_dimensions)
    processed = 0

    for document in load_documents(settings.data_dir / "processed"):
        document_rid = database.upsert_document(document)
        chunks = chunk_text(
            document["text"],
            settings.chunk_size_chars,
            settings.chunk_overlap_chars,
        )
        if not chunks:
            continue
        vectors = embed_texts(client, settings, chunks)

        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            chunk_id = hashlib.sha256(
                f"{document['url']}:{document['content_hash']}:{index}".encode()
            ).hexdigest()
            chunk_rid = database.insert_chunk(
                document_rid, chunk_id, chunk, vector, document["url"]
            )
            if not use_llm:
                continue
            extracted = extract_entities(client, settings, chunk)
            entity_rids = {}
            for entity in extracted.get("entities", []):
                name = str(entity.get("name", "")).strip()
                entity_type = str(entity.get("type", "unknown")).strip()
                if not name:
                    continue
                entity_rid = database.upsert_entity(
                    name, entity_type,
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
                    LOGGER.warning("Ignoring relationship with non-local evidence")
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
        processed += 1
        LOGGER.info("Processed %s", document["url"])
    return processed
