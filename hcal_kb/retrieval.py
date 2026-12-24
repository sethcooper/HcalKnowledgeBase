"""Hybrid retrieval from the HCAL knowledge base."""

import re

from hcal_kb.arcadedb import ArcadeDB
from hcal_kb.extract import embed_query, get_client
from hcal_kb.temporal import incident_summary_year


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


# Words that ask about an incident rather than describe one. Requiring them
# would exclude incidents that are simply worded differently.
_INCIDENT_FILLER_WORDS = {
    "cms", "hcal", "ever", "ago", "date", "day", "often", "many", "times",
    "last", "latest", "newest", "most", "recent", "recently", "first",
    "earliest", "oldest", "any", "again", "since",
    "error", "errors", "issue", "issues", "problem", "problems", "fault",
    "faults", "failure", "failures", "incident", "incidents", "event",
    "events", "occurrence", "instance",
    "occur", "occurs", "occurred", "occurring", "happen", "happens",
    "happened", "happening", "see", "seen", "saw", "observe", "observed",
    "appear", "appeared", "report", "reported", "find", "found", "get",
    "got", "list", "show", "tell", "me", "us", "give",
}


# Pages often use the short form where a question uses the long one.
_ABBREVIATIONS = {
    "bias voltage": "bv",
    "high voltage": "hv",
    "low voltage": "lv",
}


# A table below a heading with a year, as counted by prepare.flatten_tables.
_YEAR_ROWS_RE = re.compile(r"\b(20\d\d)\b[^:]{0,40}: (\d+) table rows\b")


def _validate_limit(limit, maximum):
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Search limit must be an integer")

    if not 1 <= limit <= maximum:
        raise ValueError(f"Search limit must be between 1 and {maximum}")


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


def search_chunks(
    settings,
    query,
    limit=5,
    client=None,
    database=None,
    documentation_only=False,
):
    """Search using vectors and complementary full-text queries.

    documentation_only leaves out dated incidents.
    """
    query = str(query or "").strip()

    if not query:
        raise ValueError("Search query must not be empty")

    _validate_limit(limit, 50)

    if client is None:
        client = get_client(settings)

    if database is None:
        database = ArcadeDB(settings)

    # Retrieve more candidates than we ultimately return, so that
    # useful results from any one retrieval method can contribute.
    candidate_limit = min(50, max(20, limit * 4))

    options = {"documentation_only": True} if documentation_only else {}

    query_vector = embed_query(client, settings, query)
    vector_results = database.search_chunks(
        query_vector,
        candidate_limit,
        **options,
    )

    keyword_query = build_keyword_query(query)
    conjunctive_query = build_conjunctive_query(query)
    phrase_query = build_phrase_query(query)

    keyword_results = (
        database.search_chunks_full_text(
            keyword_query, candidate_limit, **options
        )
        if keyword_query else []
    )
    conjunctive_results = (
        database.search_chunks_full_text(
            conjunctive_query, candidate_limit, **options
        )
        if conjunctive_query else []
    )
    phrase_results = (
        database.search_chunks_full_text(
            phrase_query, candidate_limit, **options
        )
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


def search_with_documentation(
    settings, query, limit=5, client=None, database=None
):
    """Search everything, and add documentation if incidents crowd it out.

    There can be hundreds of similar incidents, and only one page that
    explains what to do. If documentation has less than half of the limit,
    the best results of a search without incidents are added on top of it.
    No incident is removed, because the question may be about incidents.
    """
    if database is None:
        database = ArcadeDB(settings)

    options = {"limit": limit, "client": client, "database": database}
    results = search_chunks(settings, query, **options)
    incidents = sum(bool(item.get("incident_date")) for item in results)
    missing = incidents - limit // 2

    if missing <= 0:
        return results

    known = {item["chunk_id"] for item in results}

    return results + [
        item
        for item in search_chunks(
            settings, query, documentation_only=True, **options
        )
        if item["chunk_id"] not in known
    ][:missing]


def build_table_count_query(query):
    """Build a query for pages that state how many rows their tables have.

    These start with lines such as "2025: 51 table rows", which are written
    by prepare.flatten_tables. If the query names something with a known
    abbreviation, only that is searched for. Otherwise any one word is
    enough, because tables rarely repeat the wording of a question. A year
    is not: it would match every table with a 2025 section.
    """
    words = [
        term for term in _meaningful_terms(query)
        if term not in _INCIDENT_FILLER_WORDS
        and not re.fullmatch(r"20\d\d", term)
    ]
    text = f" {' '.join(words)} "
    subjects = [
        subject
        for name, short in _ABBREVIATIONS.items()
        if f" {name} " in text or f" {short} " in text
        for subject in (f'"{name}"', short)
    ] or words

    return f'"table rows" AND ({" OR ".join(subjects)})' if subjects else ""


def table_rows_by_year(text, start_date=None, end_date=None):
    """Read lines such as "2025: 51 table rows" as {2025: 51}.

    Only years within the period are returned.
    """
    first = int(start_date[:4]) if start_date else 0
    last = int(end_date[:4]) if end_date else 9999
    rows = {}

    for year, count in _YEAR_ROWS_RE.findall(str(text or "")):
        if first <= int(year) <= last:
            rows[int(year)] = rows.get(int(year), 0) + int(count)

    return rows


def search_table_counts(
    settings, query, start_date=None, end_date=None, limit=2, database=None
):
    """Find pages about a subject that have a table for a year in the period.

    Results carry table_rows, the number of rows for each of those years.
    """
    count_query = build_table_count_query(query)

    if not count_query:
        return []

    if database is None:
        database = ArcadeDB(settings)

    results = []

    # Many pages have some table and mention the subject, so look at all of
    # them before deciding which have a table for the right year.
    for item in database.search_chunks_full_text(count_query, 50):
        rows = table_rows_by_year(item.get("text"), start_date, end_date)
        if rows:
            results.append({**item, "table_rows": rows})

    return results[:limit]


def build_incident_queries(query):
    """Return Lucene queries for an incident, strictest first.

    Results are sorted by date rather than relevance, so every match must
    really be about the incident: a loose match that is newer would hide
    the right answer. Each query therefore requires all identifiers (terms
    with a digit, such as HBP12) together with the descriptive words:

    1. as one phrase, e.g. "bad data rate"
    2. as any three-word phrase, if there are more than three words
    3. anywhere in the text
    """
    # Keep dots inside a term: HBHE.CR35 is indexed as one token.
    terms = list(dict.fromkeys(
        term
        for term in re.findall(
            r"[a-z0-9]+(?:\.[a-z0-9]+)*", str(query).casefold()
        )
        if term not in _STOP_WORDS and len(term) > 1
    ))
    # If a question contains nothing but filler, search for that instead.
    terms = [
        term for term in terms if term not in _INCIDENT_FILLER_WORDS
    ] or terms

    identifiers = [term for term in terms if re.search(r"\d", term)]
    words = [term for term in terms if term not in identifiers]

    descriptions = []
    if len(words) > 1:
        descriptions.append(f'"{" ".join(words)}"')
    if len(words) > 3:
        phrases = [
            f'"{" ".join(words[index:index + 3])}"'
            for index in range(len(words) - 2)
        ]
        descriptions.append(f"({' OR '.join(phrases)})")
    if words:
        descriptions.append(" AND ".join(words))

    if not descriptions:
        return [" AND ".join(identifiers)] if identifiers else []

    return [
        " AND ".join([description, *identifiers])
        for description in descriptions
    ]


def search_incidents(
    settings,
    query,
    limit=100,
    start_date=None,
    end_date=None,
    newest_first=True,
    database=None,
):
    """Search dated incident chunks, ordered by date.

    Uses the strictest query from build_incident_queries that matches.
    """
    query = str(query or "").strip()

    if not query:
        raise ValueError("Search query must not be empty")

    _validate_limit(limit, 500)

    if database is None:
        database = ArcadeDB(settings)

    for incident_query in build_incident_queries(query):
        results = database.search_incidents_full_text(
            incident_query,
            limit=limit,
            start_date=start_date,
            end_date=end_date,
            newest_first=newest_first,
        )
        if results:
            return results

    return []


def search_undated_incidents(
    settings,
    query,
    start_date=None,
    end_date=None,
    newest_first=True,
    database=None,
):
    """Search year-long incident lists, which give no dates.

    Results carry an undated_year and are ordered by it. Only the strictest
    query is used: these lists cover so many topics that words scattered
    across one would match almost anything.
    """
    queries = build_incident_queries(query)

    if not queries:
        return []

    if database is None:
        database = ArcadeDB(settings)

    first_year = int(start_date[:4]) if start_date else None
    last_year = int(end_date[:4]) if end_date else None
    results = []

    for item in database.search_undated_incident_text(queries[0]):
        year = incident_summary_year(
            item.get("document_title"), item.get("text")
        )
        if (
            year is None
            or (first_year is not None and year < first_year)
            or (last_year is not None and year > last_year)
        ):
            continue
        results.append({**item, "undated_year": year})

    return sorted(
        results,
        key=lambda item: item["undated_year"],
        reverse=newest_first,
    )
