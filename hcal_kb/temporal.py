"""Recognise questions about when something happened."""

from __future__ import annotations

import re

from dataclasses import dataclass
from datetime import date, timedelta


_YEAR = r"(20\d{2})"

_BETWEEN_RE = re.compile(
    rf"\b(?:between|from)\s+{_YEAR}\s+(?:and|to|until|till)\s+{_YEAR}\b"
)
_BOUNDED_YEAR_RE = re.compile(
    rf"\b(since|from|after|before|until|till)\s+{_YEAR}\b"
)
# LHC runs in whole calendar years, so that commissioning is included.
# Only 1 to 3 match: "run 400895" is a CMS run number.
_LHC_RUN_RE = re.compile(r"\b(?:lhc\s+)?run[\s-]?([123])\b(?![.\d])")
_LHC_RUN_YEARS = {1: (2009, 2013), 2: (2015, 2018), 3: (2022, 2026)}

_YEAR_RE = re.compile(rf"\b{_YEAR}\b")
_NAMED_YEAR_RE = re.compile(r"\b(this|last|previous)\s+year\b")
_PERIOD_RE = re.compile(
    r"\b(?:last|past|previous)\s+(?:(\d{1,3})\s+)?(day|week|month|year)s?\b"
)
_OLDEST_RE = re.compile(
    r"\b(?:earliest|oldest|first\s+(?:time|occurrence|instance)"
    r"|when\b.*\bfirst)\b"
)
_NEWEST_RE = re.compile(
    r"\b(?:last|latest|newest|(?:most\s+)?recent|recently)\b"
)
# "How do I install the latest version?" is not about an incident.
_PROCEDURE_RE = re.compile(
    r"\bhow\s+(?:do|can|should|to)\b|\bwhat\s+should\b"
)

_PERIOD_DAYS = {"day": 1, "week": 7, "month": 31, "year": 366}


_SUMMARY_YEAR_RE = re.compile(
    r"\bSummary of (\d{4}) issues\b",
    re.IGNORECASE,
)


def incident_summary_year(title, text=""):
    """Return the year covered by an incident summary, or None."""
    match = (
        _SUMMARY_YEAR_RE.search(str(title or ""))
        or _SUMMARY_YEAR_RE.search(str(text or ""))
    )
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class TemporalQuestion:
    """How to order and filter incidents, and what to search for."""

    search_text: str
    newest_first: bool = True
    start_date: str | None = None
    end_date: str | None = None


def parse_temporal_question(question, today=None):
    """Return a TemporalQuestion, or None if time plays no role.

    search_text is the question without its time expressions, so that
    "last year" or "2025" is not searched for as text.
    """
    text = " ".join(str(question or "").casefold().split())

    if _PROCEDURE_RE.search(text):
        return None

    today = today or date.today()
    start = end = None
    found = False

    def take(pattern):
        """Remove the first match from the text and return it."""
        nonlocal text, found
        match = pattern.search(text)
        if match:
            found = True
            text = f"{text[:match.start()]} {text[match.end():]}"
        return match

    if match := take(_LHC_RUN_RE):
        first, last = _LHC_RUN_YEARS[int(match.group(1))]
        start, end = date(first, 1, 1), date(last, 12, 31)

    # A year is more precise than an LHC run, so it takes precedence.
    if match := take(_BETWEEN_RE):
        first, last = sorted(map(int, match.groups()))
        start, end = date(first, 1, 1), date(last, 12, 31)
    elif match := take(_BOUNDED_YEAR_RE):
        word, year = match.group(1), int(match.group(2))
        start = end = None
        if word in ("since", "from"):
            start = date(year, 1, 1)
        elif word == "after":
            start = date(year + 1, 1, 1)
        elif word == "before":
            end = date(year - 1, 12, 31)
        else:
            end = date(year, 12, 31)
    elif match := take(_NAMED_YEAR_RE):
        year = today.year - (match.group(1) != "this")
        start, end = date(year, 1, 1), date(year, 12, 31)
    elif match := take(_PERIOD_RE):
        days = int(match.group(1) or 1) * _PERIOD_DAYS[match.group(2)]
        start, end = today - timedelta(days=days), None
    elif match := take(_YEAR_RE):
        year = int(match.group(1))
        start, end = date(year, 1, 1), date(year, 12, 31)

    oldest = bool(_OLDEST_RE.search(text))
    found = found or oldest or bool(_NEWEST_RE.search(text))

    if not found:
        return None

    return TemporalQuestion(
        search_text=" ".join(text.split()),
        newest_first=not oldest,
        start_date=start.isoformat() if start else None,
        end_date=end.isoformat() if end else None,
    )
