import json
import logging
import re
import math

import httpx

LOGGER = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)


def sql_literal(value: str) -> str:
    """Convert text into a safe ArcadeDB SQL string literal.

    Control characters are replaced with spaces so that document
    text cannot introduce literal line breaks into generated SQL.
    """
    if value is None:
        return "NULL"

    value = str(value)

    # Replace line breaks, tabs, and other ASCII control characters.
    value = re.sub(r"[\x00-\x1f\x7f]", " ", value)

    # Also normalize Unicode line and paragraph separators.
    value = value.replace("\u2028", " ").replace("\u2029", " ")

    # Escape backslashes and single quotes for ArcadeDB SQL.
    value = value.replace("\\", "\\\\")
    value = value.replace("'", "\\'")

    return f"'{value}'"


class ArcadeDB:
    def __init__(self, settings):
        self.settings = settings
        self.base = settings.arcadedb_url
        self.database = settings.arcadedb_database
        self.auth = (settings.arcadedb_user, settings.arcadedb_password)
        LOGGER.info(f"INFO: ArcadeDB: using database {self.database}")
    
    def _post(self, endpoint, sql, language="sql", session=None):
        url = f"{self.base}/api/v1/{endpoint}/{self.database}"
        try:
            response = httpx.post(
                url,
                auth=self.auth,
                json={"language": language, "command": sql},
                headers={"arcadedb-session-id": session} if session else {},
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"ArcadeDB {endpoint} failed with HTTP "
                f"{exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Cannot connect to ArcadeDB at {url}: {exc}. "
                "Check that ArcadeDB is running and that "
                "ARCADEDB_URL is correct."
            ) from exc

        if payload.get("errors"):
            raise RuntimeError(json.dumps(payload["errors"]))

        return payload

    def _add_document_titles(self, rows):
        """Add source-document titles to chunk search results."""
        results = []
        titles = {}
    
        for row in rows:
            url = row.get("document_url")
    
            if url not in titles:
                document_rows = self.query(
                    "SELECT title FROM Document WHERE url = "
                    f"{sql_literal(url)}"
                ) if url else []
    
                titles[url] = (
                    document_rows[0].get("title")
                    if document_rows else None
                )
    
            result = {
                "chunk_rid": row.get("chunk_rid"),
                "chunk_id": row.get("chunk_id"),
                "text": row.get("text", ""),
                "document_title": titles[url],
                "document_url": url,
            }
    
            if row.get("distance") is not None:
                result["distance"] = float(row["distance"])
    
            if row.get("keyword_score") is not None:
                result["keyword_score"] = float(row["keyword_score"])

            if row.get("incident_date") is not None:
                result["incident_date"] = row["incident_date"]
    
            results.append(result)
    
        return results

    def command(self, sql):
        return self._post("command", sql)

    def transaction(self, statements, batch_size=1000):
        """Run SQL statements so that either all of them apply or none.

        They are sent in batches, because the server can run out of memory
        on one long script.
        """
        response = httpx.post(
            f"{self.base}/api/v1/begin/{self.database}",
            auth=self.auth, timeout=60,
        )
        response.raise_for_status()
        session = response.headers["arcadedb-session-id"]
        try:
            for start in range(0, len(statements), batch_size):
                script = ";\n".join(statements[start:start + batch_size])
                self._post("command", script + ";", "sqlscript", session)
        except BaseException:
            self._end_transaction("rollback", session)
            raise
        self._end_transaction("commit", session).raise_for_status()

    def _end_transaction(self, action, session):
        return httpx.post(
            f"{self.base}/api/v1/{action}/{self.database}",
            auth=self.auth, timeout=300,
            headers={"arcadedb-session-id": session},
        )

    def query(self, sql):
        payload = self._post("query", sql)
        return payload.get("result", [])

    def init_schema(self, dimensions):
        statements = [
            "CREATE VERTEX TYPE Document IF NOT EXISTS",
            "CREATE VERTEX TYPE Chunk IF NOT EXISTS",
            "CREATE VERTEX TYPE Entity IF NOT EXISTS",
            "CREATE EDGE TYPE HAS_CHUNK IF NOT EXISTS",
            "CREATE EDGE TYPE MENTIONS IF NOT EXISTS",
            "CREATE EDGE TYPE RELATED_TO IF NOT EXISTS",
            "CREATE PROPERTY Chunk.embedding IF NOT EXISTS ARRAY_OF_FLOATS",
            "CREATE PROPERTY Chunk.text IF NOT EXISTS STRING",
            (
                "CREATE INDEX IF NOT EXISTS ON Chunk (text) FULL_TEXT "
                "METADATA {"
                '"analyzer": '
                '"org.apache.lucene.analysis.en.EnglishAnalyzer", '
                '"defaultOperator": "OR"'
                "}"
            ),
            "CREATE PROPERTY Chunk.chunk_id IF NOT EXISTS STRING",
            "CREATE PROPERTY Chunk.document_url IF NOT EXISTS STRING",
            "CREATE PROPERTY Chunk.incident_date IF NOT EXISTS STRING",
            "CREATE PROPERTY Chunk.llm_status IF NOT EXISTS STRING",
            "CREATE PROPERTY Document.url IF NOT EXISTS STRING",
            "CREATE PROPERTY Document.title IF NOT EXISTS STRING",
            "CREATE PROPERTY Document.content_hash IF NOT EXISTS STRING",
            "CREATE PROPERTY Entity.name IF NOT EXISTS STRING",
            "CREATE PROPERTY Entity.entity_type IF NOT EXISTS STRING",
            "CREATE PROPERTY Entity.description IF NOT EXISTS STRING",
            (
                "CREATE INDEX IF NOT EXISTS ON Chunk (chunk_id) "
                "UNIQUE"
            ),
            (
                "CREATE INDEX IF NOT EXISTS ON Entity (name, entity_type) "
                "NOTUNIQUE"
            ),
            (
                "CREATE INDEX IF NOT EXISTS ON Chunk (embedding) LSM_VECTOR "
                f"METADATA {{dimensions: {int(dimensions)}, similarity: 'COSINE'}}"
            ),
            (
                "CREATE INDEX IF NOT EXISTS ON Document (url) "
                "UNIQUE"
            ),
        ]
        for statement in statements:
            self.command(statement)

    def upsert_document(self, document):
        url = sql_literal(document["url"])
        title = sql_literal(document["title"])
        digest = sql_literal(document["content_hash"])
        self.command(
            "UPDATE Document SET title = "
            f"{title}, content_hash = {digest} UPSERT WHERE url = {url}"
        )
        rows = self.query(f"SELECT FROM Document WHERE url = {url}")
        if not rows:
            self.command(
                f"CREATE VERTEX Document SET url = {url}, title = {title}, "
                f"content_hash = {digest}"
            )
            rows = self.query(f"SELECT FROM Document WHERE url = {url}")
        return rows[0]["@rid"]

    @staticmethod
    def embedding_literal(values):
        """Format a finite numeric embedding as an ArcadeDB list."""
        numbers = [float(value) for value in values]

        if not numbers:
            raise ValueError("Embedding is empty")

        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("Embedding contains non-finite values")

        return "[" + ", ".join(repr(value) for value in numbers) + "]"

    def get_chunk_rid(self, chunk_id):
        """Return the existing chunk RID, or None if it does not exist."""
        rows = self.query(
            "SELECT FROM Chunk WHERE chunk_id = "
            f"{sql_literal(chunk_id)}"
        )
        if not rows:
            return None
        return rows[0]["@rid"]

    def insert_chunk(self, document_rid, chunk_id, text, vector, url):
        rid = sql_literal(chunk_id)
        chunk_rid = self.get_chunk_rid(chunk_id)

        if chunk_rid is None:
            vector_sql = self.embedding_literal(vector)
            self.command(
                "CREATE VERTEX Chunk SET "
                f"chunk_id = {rid}, text = {sql_literal(text)}, "
                f"document_url = {sql_literal(url)}, "
                "llm_status = 'pending', "
                f"embedding = {vector_sql}"
            )
            chunk_rows = self.query(
                f"SELECT FROM Chunk WHERE chunk_id = {rid}"
            )
            if not chunk_rows:
                raise RuntimeError(
                    f"ArcadeDB did not return newly created chunk {chunk_id}"
                )
            chunk_rid = chunk_rows[0]["@rid"]

        # Ensure the document-to-chunk edge exists, including when the
        # chunk was already present from an earlier run.
        existing_edges = self.query(
            "SELECT FROM HAS_CHUNK WHERE out = "
            f"{document_rid} AND in = {chunk_rid}"
        )
        if not existing_edges:
            self.command(
                f"CREATE EDGE HAS_CHUNK FROM {document_rid} TO {chunk_rid}"
            )

        return chunk_rid

    def incident_years(self):
        """Return the years for which there are dated incidents."""
        rows = self.query(
            "SELECT DISTINCT incident_date FROM Chunk "
            "WHERE incident_date IS NOT NULL"
        )
        return sorted({int(row["incident_date"][:4]) for row in rows})

    def delete_outdated_chunks(self, url, current_chunk_ids):
        """Delete a document's chunks that are not in current_chunk_ids.

        Relationships whose evidence is a deleted chunk are removed too.
        Returns the number of chunks deleted.
        """
        current = set(current_chunk_ids)
        outdated = [
            row
            for row in self.query(
                "SELECT @rid AS chunk_rid, chunk_id FROM Chunk "
                f"WHERE document_url = {sql_literal(url)}"
            )
            if row.get("chunk_id") not in current
        ]

        for start in range(0, len(outdated), 100):
            batch = outdated[start:start + 100]
            rids = ", ".join(sql_literal(row["chunk_rid"]) for row in batch)

            # ArcadeDB can reuse record IDs, so evidence must go first.
            self.command(
                f"DELETE FROM RELATED_TO WHERE evidence_chunk IN [{rids}]"
            )
            for row in batch:
                # Deleting a vertex also deletes its edges.
                self.command(f"DELETE FROM {row['chunk_rid']}")

        return len(outdated)

    def upsert_entity(self, name, entity_type, description):
        rows = self.query(
            "SELECT FROM Entity WHERE name = "
            f"{sql_literal(name)} AND entity_type = {sql_literal(entity_type)}"
        )
        if rows:
            return rows[0]["@rid"]
        self.command(
            "CREATE VERTEX Entity SET "
            f"name = {sql_literal(name)}, "
            f"entity_type = {sql_literal(entity_type)}, "
            f"description = {sql_literal(description)}"
        )
        rows = self.query(
            "SELECT FROM Entity WHERE name = "
            f"{sql_literal(name)} AND entity_type = {sql_literal(entity_type)}"
        )
        return rows[0]["@rid"]

    def is_chunk_llm_complete(self, chunk_rid):
        """Return True if Qwen extraction completed for this chunk."""
        rows = self.query(f"SELECT FROM {chunk_rid}")
        if not rows:
            raise RuntimeError(
                f"Cannot find chunk {chunk_rid} in ArcadeDB"
            )
        return rows[0].get("llm_status") == "complete"

    def mark_chunk_llm_complete(self, chunk_rid):
        """Mark a chunk complete after all extraction writes succeed."""
        self.command(
            f"UPDATE {chunk_rid} SET llm_status = 'complete'"
        )

    def add_mention(self, chunk_rid, entity_rid):
        existing = self.query(
            "SELECT FROM MENTIONS WHERE "
            f"out = {chunk_rid} AND in = {entity_rid}"
        )
        if existing:
            return

        self.command(
            f"CREATE EDGE MENTIONS FROM {chunk_rid} TO {entity_rid}"
        )

    def add_relationship(
        self,
        source_rid,
        target_rid,
        predicate,
        confidence,
        evidence,
        chunk_rid,
    ):
        predicate_sql = sql_literal(predicate)
        evidence_sql = sql_literal(evidence)
        chunk_sql = sql_literal(chunk_rid)

        existing = self.query(
            "SELECT FROM RELATED_TO WHERE "
            f"out = {source_rid} AND "
            f"in = {target_rid} AND "
            f"predicate = {predicate_sql} AND "
            f"evidence = {evidence_sql} AND "
            f"evidence_chunk = {chunk_sql}"
        )
        if existing:
            return

        self.command(
            "CREATE EDGE RELATED_TO FROM "
            f"{source_rid} TO {target_rid} SET "
            f"predicate = {predicate_sql}, "
            f"confidence = {float(confidence):.4f}, "
            f"evidence = {evidence_sql}, "
            f"evidence_chunk = {chunk_sql}"
        )

    
    def search_chunks(self, query_vector, limit=5, documentation_only=False):
        """Return the nearest chunks and their source-document metadata.

        documentation_only leaves out dated incidents. It compares every
        other chunk instead of using the vector index, whose nearest
        neighbours may all be incidents.
        """
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("Search limit must be an integer")

        if not 1 <= limit <= 50:
            raise ValueError("Search limit must be between 1 and 50")

        vector_sql = self.embedding_literal(query_vector)

        if documentation_only:
            return self._add_document_titles(self.query(
                "SELECT @rid AS chunk_rid, chunk_id, text, document_url, "
                f"1 - vectorCosineSimilarity(embedding, {vector_sql}) "
                "AS distance FROM Chunk WHERE incident_date IS NULL "
                f"ORDER BY distance LIMIT {limit}"
            ))

        rows = self.query(
            "SELECT @rid AS chunk_rid, chunk_id, text, "
            "document_url, incident_date, distance "
            "FROM (SELECT expand(vectorNeighbors("
            f"'Chunk[embedding]', {vector_sql}, {limit}))) "
            "ORDER BY distance"
        )

        return self._add_document_titles(rows)


    def search_chunks_full_text(
        self, query, limit=20, documentation_only=False
    ):
        """Search chunks using ArcadeDB's full-text index and BM25 ranking.

        documentation_only leaves out dated incidents.
        """
        query = str(query or "").strip()

        if not query:
            return []

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("Search limit must be an integer")

        if not 1 <= limit <= 50:
            raise ValueError("Search limit must be between 1 and 50")

        rows = self.query(
            "SELECT @rid AS chunk_rid, chunk_id, text, "
            "document_url, incident_date, $score AS keyword_score "
            "FROM Chunk "
            "WHERE SEARCH_INDEX('Chunk[text]', "
            f"{sql_literal(query)}) = true "
            + ("AND incident_date IS NULL " if documentation_only else "")
            + "ORDER BY keyword_score DESC "
            f"LIMIT {limit}"
        )

        return self._add_document_titles(rows)


    def search_incidents_full_text(
        self,
        query,
        limit=200,
        start_date=None,
        end_date=None,
        newest_first=True,
    ):
        """Find matching dated incident chunks, ordered by date."""
        query = str(query or "").strip()

        if not query:
            return []

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("Search limit must be an integer")

        if not 1 <= limit <= 500:
            raise ValueError("Search limit must be between 1 and 500")

        conditions = [
            "incident_date IS NOT NULL",
            (
                "SEARCH_INDEX('Chunk[text]', "
                f"{sql_literal(query)}) = true"
            ),
        ]

        if start_date:
            conditions.append(
                f"incident_date >= {sql_literal(start_date)}"
            )

        if end_date:
            conditions.append(
                f"incident_date <= {sql_literal(end_date)}"
            )

        direction = "DESC" if newest_first else "ASC"

        rows = self.query(
            "SELECT @rid AS chunk_rid, chunk_id, text, "
            "document_url, incident_date, $score AS keyword_score "
            "FROM Chunk WHERE "
            + " AND ".join(conditions)
            + f" ORDER BY incident_date {direction}, keyword_score DESC "
            + f"LIMIT {limit}"
        )

        return self._add_document_titles(rows)


    def search_undated_incident_text(self, query, limit=100):
        """Find matching undated chunks on pages that have dated incidents.

        These are lists covering a whole year, such as "Other bad data".
        """
        query = str(query or "").strip()

        if not query:
            return []

        pages = self.query(
            "SELECT DISTINCT document_url FROM Chunk "
            "WHERE incident_date IS NOT NULL"
        )
        urls = ", ".join(
            sql_literal(page["document_url"])
            for page in pages if page.get("document_url")
        )

        if not urls:
            return []

        rows = self.query(
            "SELECT @rid AS chunk_rid, chunk_id, text, "
            "document_url, $score AS keyword_score "
            "FROM Chunk WHERE incident_date IS NULL "
            f"AND document_url IN [{urls}] "
            f"AND SEARCH_INDEX('Chunk[text]', {sql_literal(query)}) = true "
            f"ORDER BY keyword_score DESC LIMIT {int(limit)}"
        )

        return self._add_document_titles(rows)


    def inspect(self, record_type, limit):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", record_type):
            raise ValueError("Invalid record type")
        return self.query(f"SELECT FROM {record_type} LIMIT {int(limit)}")


    def set_chunk_incident_date(self, chunk_rid, incident_date):
        """Set or clear the incident date associated with a chunk."""
        self.command(
            f"UPDATE {chunk_rid} SET incident_date = "
            f"{sql_literal(incident_date)}"
        )
