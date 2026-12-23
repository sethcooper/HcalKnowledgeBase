"""Hybrid retrieval from the HCAL knowledge base."""

import re

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import embed_query, get_client


# Common question words that add little value to keyword retrieval.
_STOP_WORDS = {
    "a", "about", "after", "all", "also", "an", "and", "are", "as",
    "at", "be", "been", "before", "being", "between", "but", "by",
    "can", "could", "did", "do", "does", "during", "for", "from",
    "had", "has", "have", "how", "i", "in", "into", "is", "it",
    "its", "last", "may", "might", "of", "on", "or", "our", "please",
    "should", "the", "their", "there", "these", "this", "those",
    "through", "time", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}


def build_keyword_query(query):
    """Build a safe Lucene OR query from meaningful words in a question."""
    terms = re.findall(r"[a-zA-Z0-9]+", str(query).casefold())

    # Preserve order while removing duplicates and common question words.
    terms = list(dict.fromkeys(
        term for term in terms
        if term not in _STOP_WORDS and len(term) > 1
    ))

    return " OR ".join(terms)


def reciprocal_rank_fusion(
    vector_results,
    keyword_results,
    limit,
    rrf_k=60,
):
    """Merge ranked result lists using Reciprocal Rank Fusion."""
    combined = {}

    for method, results in (
        ("vector", vector_results),
        ("keyword", keyword_results),
    ):
        for rank, result in enumerate(results, start=1):
            key = result.get("chunk_id") or result.get("chunk_rid")

            if key is None:
                continue

            if key not in combined:
                combined[key] = dict(result)
                combined[key]["retrieval_score"] = 0.0

            combined[key]["retrieval_score"] += (
                1.0 / (rrf_k + rank)
            )
            combined[key][f"{method}_rank"] = rank

            # Retain metadata from either leg if the other omitted it.
            for field, value in result.items():
                if combined[key].get(field) is None and value is not None:
                    combined[key][field] = value

    ranked = sorted(
        combined.values(),
        key=lambda item: item["retrieval_score"],
        reverse=True,
    )

    return ranked[:limit]


def search_chunks(settings, query, limit=5, client=None, database=None):
    """Search using dense vectors and full-text keyword retrieval.

    Args:
        settings: HCAL knowledge-base settings.
        query: Natural-language search question.
        limit: Maximum number of final chunks to return.
        client: Optional embedding client, useful for testing.
        database: Optional ArcadeDB instance, useful for testing.

    Returns:
        A ranked list of chunks with source metadata and retrieval scores.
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

    # Retrieve more candidates than we ultimately return. This gives
    # either retrieval method a chance to contribute useful results.
    candidate_limit = min(50, max(20, limit * 4))

    query_vector = embed_query(client, settings, query)
    vector_results = database.search_chunks(
        query_vector,
        candidate_limit,
    )

    keyword_query = build_keyword_query(query)
    keyword_results = []

    if keyword_query:
        keyword_results = database.search_chunks_full_text(
            keyword_query,
            candidate_limit,
        )

    return reciprocal_rank_fusion(
        vector_results,
        keyword_results,
        limit,
    )
