"""Hybrid retrieval from the HCAL knowledge base."""

import re

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import embed_query, get_client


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


def _meaningful_terms(query):
    """Return ordered, unique terms after removing common question words."""
    terms = re.findall(r"[a-zA-Z0-9]+", str(query).casefold())

    return list(dict.fromkeys(
        term for term in terms
        if term not in _STOP_WORDS and len(term) > 1
    ))


def build_keyword_query(query):
    """Build a broad Lucene OR query from meaningful words."""
    return " OR ".join(_meaningful_terms(query))


def build_conjunctive_query(query, max_terms=3):
    """Require the first few meaningful terms to occur in a result.

    Limiting the conjunction avoids requiring every word in a natural-
    language question to appear in the source passage.
    """
    terms = _meaningful_terms(query)[:max_terms]
    return " AND ".join(terms)


def build_phrase_query(query, phrase_length=3, max_phrases=5):
    """Build an OR query of short, ordered phrases from the question.

    Short phrases are more tolerant of extra words in the question than
    one long phrase. For example, a question containing "bad data rate
    error occurred" produces "bad data rate" as one of its candidates.
    """
    terms = _meaningful_terms(query)

    if len(terms) < 2:
        return ""

    phrase_length = max(2, min(int(phrase_length), len(terms)))

    phrases = [
        " ".join(terms[index:index + phrase_length])
        for index in range(len(terms) - phrase_length + 1)
    ]

    # Preserve question order and avoid repeated phrase searches.
    phrases = list(dict.fromkeys(phrases))[:max_phrases]

    return " OR ".join(f'"{phrase}"' for phrase in phrases)


def reciprocal_rank_fusion(
    vector_results,
    keyword_results,
    limit,
    rrf_k=60,
    additional_ranked_lists=None,
):
    """Merge ranked result lists using Reciprocal Rank Fusion.

    additional_ranked_lists is an optional list of (name, results) pairs.
    Each list contributes independently to the fused score.
    """
    combined = {}

    ranked_lists = [
        ("vector", vector_results),
        ("keyword", keyword_results),
    ]
    ranked_lists.extend(additional_ranked_lists or [])

    for method, results in ranked_lists:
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
    """Search using vectors and complementary full-text queries."""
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

    # Retrieve more candidates than we ultimately return, so that
    # useful results from any one retrieval method can contribute.
    candidate_limit = min(50, max(20, limit * 4))

    query_vector = embed_query(client, settings, query)
    vector_results = database.search_chunks(
        query_vector,
        candidate_limit,
    )

    keyword_query = build_keyword_query(query)
    conjunctive_query = build_conjunctive_query(query)
    phrase_query = build_phrase_query(query)

    keyword_results = (
        database.search_chunks_full_text(keyword_query, candidate_limit)
        if keyword_query else []
    )
    conjunctive_results = (
        database.search_chunks_full_text(
            conjunctive_query, candidate_limit
        )
        if conjunctive_query else []
    )
    phrase_results = (
        database.search_chunks_full_text(phrase_query, candidate_limit)
        if phrase_query else []
    )

    return reciprocal_rank_fusion(
        vector_results,
        keyword_results,
        limit,
        additional_ranked_lists=[
            ("conjunctive", conjunctive_results),
            ("phrase", phrase_results),
        ],
    )


def search_incidents(
    settings,
    query,
    limit=100,
    start_date=None,
    end_date=None,
    database=None,
):
    """Search dated incident chunks, newest first."""
    query = str(query or "").strip()

    if not query:
        raise ValueError("Search query must not be empty")

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Search limit must be an integer")

    if not 1 <= limit <= 500:
        raise ValueError("Search limit must be between 1 and 500")

    if database is None:
        database = ArcadeDB(settings)

    keyword_query = build_keyword_query(query)

    if not keyword_query:
        return []

    return database.search_incidents_full_text(
        keyword_query,
        limit=limit,
        start_date=start_date,
        end_date=end_date,
    )
