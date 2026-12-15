"""Semantic retrieval from the HCAL knowledge base."""

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import embed_query, get_client


def search_chunks(settings, query, limit=5, client=None, database=None):
    """Search for document chunks relevant to a natural-language query.

    Args:
        settings: HCAL knowledge-base settings.
        query: Natural-language search question.
        limit: Maximum number of chunks to return.
        client: Optional embedding client, useful for testing.
        database: Optional ArcadeDB instance, useful for testing.

    Returns:
        A list of chunks with source-document metadata and distance.
    """
    query = str(query or "").strip()

    if not query:
        raise ValueError("Search query must not be empty")

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Search limit must be an integer")

    if not 1 <= limit <= 50:
        raise ValueError("Search limit must be between 1 and 50")

    if client is None:
        client = get_client(settings)

    if database is None:
        database = ArcadeDB(settings)

    query_vector = embed_query(client, settings, query)

    return database.search_chunks(query_vector, limit)
