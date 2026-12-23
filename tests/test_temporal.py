from datetime import date

import pytest

from hcal_kb.temporal import parse_temporal_question


TODAY = date(2026, 12, 23)


@pytest.mark.parametrize(
    "question, newest_first, start, end",
    [
        ("When was the last bad data rate error?", True, None, None),
        ("What is the most recent HF issue?", True, None, None),
        ("Has HBP12 failed recently?", True, None, None),
        ("When was the first time HBP12 failed?", False, None, None),
        ("What was the earliest HF deadtime?", False, None, None),
        ("Bad fibers in 2025", True, "2025-01-01", "2025-12-31"),
        ("Bad fibers since 2025", True, "2025-01-01", None),
        ("Bad fibers after 2024", True, "2025-01-01", None),
        ("Bad fibers before 2025", True, None, "2024-12-31"),
        ("Bad fibers until 2025", True, None, "2025-12-31"),
        (
            "Bad fibers between 2024 and 2025",
            True, "2024-01-01", "2025-12-31",
        ),
        ("Bad fibers in Run 3", True, "2022-01-01", "2026-12-31"),
        ("Bad fibers in LHC run-2", True, "2015-01-01", "2018-12-31"),
        # A year is more precise than an LHC run.
        ("Bad fibers in Run 3 in 2025", True, "2025-01-01", "2025-12-31"),
        ("Bad fibers in Run 3 since 2025", True, "2025-01-01", None),
        ("Bad fibers this year", True, "2026-01-01", "2026-12-31"),
        ("Bad fibers last year", True, "2025-01-01", "2025-12-31"),
        ("Bad fibers in the last week", True, "2026-12-16", None),
        ("Bad fibers in the past 10 days", True, "2026-12-13", None),
        (
            "What was the first bad fiber in 2025?",
            True, "2025-01-01", "2025-12-31",
        ),
        (
            "When was the first bad fiber in 2025?",
            False, "2025-01-01", "2025-12-31",
        ),
    ],
)
def test_parse_temporal_question(question, newest_first, start, end):
    result = parse_temporal_question(question, today=TODAY)

    assert result.newest_first is newest_first
    assert (result.start_date, result.end_date) == (start, end)


@pytest.mark.parametrize(
    "question",
    [
        "What does RSManager do?",
        "How do I install the latest RSManager version?",
        "What should I do first when a fiber is bad?",
        "Which fiber was masked in run 400895?",
        "",
        None,
    ],
)
def test_parse_temporal_question_ignores_other_questions(question):
    assert parse_temporal_question(question, today=TODAY) is None


def test_search_text_excludes_dates():
    result = parse_temporal_question(
        "How often did HBP12 fail since 2024?", today=TODAY
    )

    assert "2024" not in result.search_text
    assert "hbp12" in result.search_text
