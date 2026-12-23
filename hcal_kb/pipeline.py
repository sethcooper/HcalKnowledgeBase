import hashlib
import logging

from datetime import datetime
import re

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import (
    chunk_text,
    chunk_incident_summary,
    embed_texts,
    extract_entities_batch,
    get_client,
    load_documents,
)
from hcal_kb.prepare import successful_crawl_records
from hcal_kb.entity_types import normalize_entity_type
from hcal_kb.entity_config import (
    canonicalize_entity,
    load_known_entities,
)

LOGGER = logging.getLogger(__name__)


_INCIDENT_YEAR_RE = re.compile(
    r"\bSummary of (\d{4}) issues\b",
    re.IGNORECASE,
)

_INCIDENT_DATE_RE = re.compile(
    r"^(\d{1,2})(?:st|nd|rd|th)\s+"
    r"(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)$",
    re.IGNORECASE,
)


def extract_incident_date(document, chunk):
    """Return an incident date as YYYY-MM-DD, or None."""
    title = str(document.get("title", ""))
    text = str(chunk)

    year_match = _INCIDENT_YEAR_RE.search(title)
    if not year_match:
        year_match = _INCIDENT_YEAR_RE.search(text)

    if not year_match:
        return None

    year = int(year_match.group(1))

    for line in text.splitlines():
        match = _INCIDENT_DATE_RE.fullmatch(line.strip())
        if match:
            day = int(match.group(1))
            month = match.group(2).capitalize()

            try:
                return datetime.strptime(
                    f"{day} {month} {year}",
                    "%d %B %Y",
                    ).date().isoformat()
            except ValueError:
                return None

    return None


def _make_chunk_id(url, content_hash, index, chunk):
    """Create a stable ID for a specific chunk of a document."""
    value = f"{url}:{content_hash}:{index}:{chunk}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def is_incident_summary(document):
    """Return True for dated incident-summary documents."""
    title = str(document.get("title", "")).casefold()
    url = str(document.get("url", "")).casefold()

    return (
        "summary" in title
        and "issues" in title
    ) or (
        "summary" in url
        and "issues" in url
    )


def _store_chunk_extraction(
    database,
    chunk_rid,
    chunk,
    extracted,
    known_entities=None,
):
    """Write one chunk's extracted entities and relationships."""
    entity_rids = {}
    known_entities = known_entities or {}

    for entity in extracted.get("entities", []):
        name, entity_type, description = canonicalize_entity(
            entity.get("name", ""),
            entity.get("type", "Unknown"),
            entity.get("description", ""),
            known_entities,
        )

        if not name:
            continue

        entity_rid = database.upsert_entity(
            name,
            entity_type,
            description,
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


def process_documents(settings, use_llm=True):
    client = get_client(settings)
    database = ArcadeDB(settings)
    database.init_schema(settings.embedding_dimensions)
    known_entities = load_known_entities()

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
            LOGGER.info(
                "Skipping document not in successful crawl manifest: %s",
                url,
            )
            continue

        required = ("url", "title", "content_hash", "text")
        if any(not document.get(key) for key in required):
            LOGGER.warning("Skipping incomplete processed document: %s", url)
            continue

        document_rid = database.upsert_document(document)

        chunker = (
            chunk_incident_summary
            if is_incident_summary(document)
            else chunk_text
        )
        
        chunks = chunker(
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
            chunk_id = _make_chunk_id(
                url,
                document["content_hash"],
                index,
                chunk,
            )

            chunk_rid = database.get_chunk_rid(chunk_id)

            record = {
                "chunk_id": chunk_id,
                "text": chunk,
                "rid": chunk_rid,
            }
            chunk_records.append(record)

            if chunk_rid is None:
                missing_chunks.append(chunk)

        # Do not make an empty embedding request when every chunk exists.
        vectors = (
            embed_texts(client, settings, missing_chunks)
            if missing_chunks
            else []
        )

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
            incident_date = (
                extract_incident_date(document, record["text"])
                if is_incident_summary(document)
                else None
            )
            
            database.set_chunk_incident_date(
                record["rid"],
                incident_date,
            )

        # The current chunks are all stored, so chunks left over from
        # earlier versions of this page can now be removed.
        removed = database.delete_outdated_chunks(
            url,
            [record["chunk_id"] for record in chunk_records],
        )
        if removed:
            LOGGER.info("Removed %d outdated chunks for %s", removed, url)

        if use_llm:
            pending_records = [
                record
                for record in chunk_records
                if not database.is_chunk_llm_complete(record["rid"])
            ]

            batch_size = settings.llm_batch_size

            for start in range(0, len(pending_records), batch_size):
                batch_records = pending_records[start:start + batch_size]

                batch_input = [
                    {
                        "chunk_id": record["chunk_id"],
                        "text": record["text"],
                    }
                    for record in batch_records
                ]

                LOGGER.info(
                    "Extracting %d chunks with id=%s in one LLM request for %s",
                    len(batch_records),
                    str([batch["chunk_id"] for batch in batch_input]),
                    url,
                )

                # This validates the complete response before any writes
                # from this batch are made.
                results = extract_entities_batch(
                    client,
                    settings,
                    batch_input,
                )

                # Persist and checkpoint each chunk independently. If a
                # later write fails, earlier completed chunks stay complete.
                for record in batch_records:
                    chunk_id = record["chunk_id"]
                    chunk_rid = record["rid"]

                    extracted = results[chunk_id]

                    _store_chunk_extraction(
                        database,
                        chunk_rid,
                        record["text"],
                        extracted,
                        known_entities,
                    )

                    database.mark_chunk_llm_complete(chunk_rid)

                LOGGER.info(
                    "Finshed extracting %d chunks with id=%s for %s",
                    len(batch_records),
                    str([batch["chunk_id"] for batch in batch_input]),
                    url,
                )

        processed += 1
        LOGGER.info("Processed %s", url)

    return processed
