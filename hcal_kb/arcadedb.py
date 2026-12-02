import json
import logging
import re
import math

import httpx

LOGGER = logging.getLogger(__name__)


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

    def command(self, sql):
        url = f"{self.base}/api/v1/command/{self.database}"
        try:
            response = httpx.post(
                url,
                auth=self.auth,
                json={"language": "sql", "command": sql},
                timeout=60,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"ArcadeDB command failed with HTTP {e.response.status_code}: "
                f"{e.response.text}\nSQL: {sql}"
            ) from e
        except httpx.RequestException as e:
            raise RuntimeError(
                f"ArcadeDB request failed before a usable response was received: "
                f"{e}\nSQL: {sql}"
            ) from e
        payload = response.json()
        if payload.get("errors"):
            raise RuntimeError(json.dumps(payload["errors"]))
        return payload

    def query(self, sql):
        url = f"{self.base}/api/v1/query/{self.database}"
        response = httpx.post(
            url,
            auth=self.auth,
            json={"language": "sql", "command": sql},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("errors"):
            raise RuntimeError(json.dumps(payload["errors"]))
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
            "CREATE PROPERTY Chunk.chunk_id IF NOT EXISTS STRING",
            "CREATE PROPERTY Chunk.document_url IF NOT EXISTS STRING",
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

    def embedding_literal(values: list[float]) -> str:
        """Format a finite numeric embedding as an ArcadeDB list."""
        numbers = [float(value) for value in values]
    
        if not numbers:
            raise ValueError("Embedding is empty")
    
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("Embedding contains non-finite values")
    
        return "[" + ", ".join(repr(value) for value in numbers) + "]"

    def insert_chunk(self, document_rid, chunk_id, text, vector, url):
        rid = sql_literal(chunk_id)
        rows = self.query(f"SELECT FROM Chunk WHERE chunk_id = {rid}")
        if rows:
            return rows[0]["@rid"]
        vector_sql = embedding_literal(vector)
        # vector_sql = "[" + ",".join(f"{float(v):.9g}" for v in vector) + "]"
        self.command(
            "CREATE VERTEX Chunk SET "
            f"chunk_id = {rid}, text = {sql_literal(text)}, "
            f"document_url = {sql_literal(url)}, embedding = {vector_sql}"
        )
        chunk_rows = self.query(f"SELECT FROM Chunk WHERE chunk_id = {rid}")
        chunk_rid = chunk_rows[0]["@rid"]
        self.command(
            f"CREATE EDGE HAS_CHUNK FROM {document_rid} TO {chunk_rid}"
        )
        return chunk_rid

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

    def add_mention(self, chunk_rid, entity_rid):
        self.command(
            f"CREATE EDGE MENTIONS FROM {chunk_rid} TO {entity_rid}"
        )

    def add_relationship(self, source_rid, target_rid, predicate,
                         confidence, evidence, chunk_rid):
        self.command(
            "CREATE EDGE RELATED_TO FROM "
            f"{source_rid} TO {target_rid} SET "
            f"predicate = {sql_literal(predicate)}, "
            f"confidence = {float(confidence):.4f}, "
            f"evidence = {sql_literal(evidence)}, "
            f"evidence_chunk = {sql_literal(chunk_rid)}"
        )

    def inspect(self, record_type, limit):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", record_type):
            raise ValueError("Invalid record type")
        return self.query(f"SELECT FROM {record_type} LIMIT {int(limit)}")
