import io

import pytest
from rich.console import Console

from scripts import evaluate


SOURCES = [
    {
        "document_url": "https://example.org/doc/summary2025/",
        "document_title": "Summary of 2025 issues",
        "incident_date": "2025-10-14",
        "text": "Bad Data  Rates",
    },
    {
        "document_url": "https://example.org/doc/summary2026/",
        "document_title": "Summary of 2026 issues",
        "incident_date": "2026-02-12",
        "text": "Bad fiber from HBP12",
    },
]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("on 2026-02-12.", True),
        ("on 12 February 2026", True),
        ("on the 12th of February 2026", True),
        ("on February 12, 2026", True),
        ("on Feb 12th 2026", True),
        ("on 2 February 2026", False),
        ("on 12 February 2025", False),
        ("on 12 February", False),
    ],
)
def test_mentions_date(text, expected):
    assert evaluate.mentions_date(text, "2026-02-12") is expected


def test_mentions_date_does_not_match_part_of_a_day():
    assert not evaluate.mentions_date("12 February 2026", "2026-02-02")


SUMMARY_2025 = "https://example.org/doc/summary2025/"
SUMMARY_2026 = "https://example.org/doc/summary2026/"


@pytest.mark.parametrize(
    "expected, ranks",
    [
        ([SUMMARY_2026], [2]),
        # All pages are needed, and each is reported.
        ([SUMMARY_2026, SUMMARY_2025], [2, 1]),
        ([SUMMARY_2025, "https://twiki.example.org/x"], [1, 0]),
        # A nested list holds alternatives.
        ([["https://twiki.example.org/x", SUMMARY_2026]], [2]),
        ([{"url": SUMMARY_2026, "text": "hbp12"}], [2]),
        ([{"url": SUMMARY_2026, "text": "bad data rates"}], [0]),
        ([{"url": SUMMARY_2025, "date": "2025-10-14"}], [1]),
        # The same path on another site is a different page.
        (["https://other.example.org/doc/summary2026/"], [0]),
        # Neither is a parent page.
        (["https://example.org/doc/"], [0]),
        # As in the crawler, only host and path identify a page.
        (["https://example.org/doc/summary2026#12th-february"], [2]),
    ],
)
def test_score_retrieval(expected, ranks):
    pages = evaluate.score_retrieval({"sources": expected}, SOURCES)

    assert [page["rank"] for page in pages] == ranks


def test_score_retrieval_without_expected_sources():
    assert evaluate.score_retrieval({}, SOURCES) is None


@pytest.mark.parametrize(
    "item, answer, problems",
    [
        ({}, "Anything", None),
        ({"dates": ["2026-02-12"]}, "On 12 February 2026", []),
        ({"dates": ["2026-02-12"]}, "Unknown", ["missing date 2026-02-12"]),
        ({"contains": [["four", 4]]}, "There were 4 issues", []),
        ({"contains": [["four", 4]]}, "In 2024", ["missing four / 4"]),
        ({"contains": ["bad fiber"]}, "A BAD\nfiber", []),
        ({"excludes": [403867]}, "Run 403775", []),
        (
            {"excludes": [403867]},
            "Run 403867",
            ["should not mention 403867"],
        ),
    ],
)
def test_score_answer(item, answer, problems):
    assert evaluate.score_answer(item, answer) == problems


def _run(item, ask=None, judge=None):
    return evaluate.run_question(
        ask or (lambda question, limit: {"answer": "Mask it", "sources": []}),
        judge,
        {"id": "q", "question": "Q?", **item},
        5,
    )


def test_run_question_records_errors_as_failures():
    def ask(question, limit):
        raise RuntimeError("LLM is down")

    result = _run({"sources": [SUMMARY_2026], "points": ["x"]}, ask)

    assert result["pages"][0]["rank"] == 0
    assert result["problems"] == ["RuntimeError: LLM is down"]


@pytest.mark.parametrize(
    "met, contains, status",
    [
        ([True, True], ["mask"], "ok"),
        ([True, False], ["mask"], "wrong"),
        ([True, True], ["power cycle"], "wrong"),
    ],
)
def test_run_question_combines_points_and_exact_checks(
    met, contains, status
):
    def judge(question, answer, points):
        assert (question, answer) == ("Q?", "Mask it")
        return [
            {"point": point, "met": value, "reason": ""}
            for point, value in zip(points, met)
        ]

    result = _run(
        {"points": ["one", "two"], "contains": contains}, judge=judge
    )

    assert evaluate.answer_status(result) == status


def test_run_question_does_not_pass_when_judge_fails():
    def judge(question, answer, points):
        raise ValueError("no JSON")

    assert evaluate.answer_status(
        _run({"points": ["one"]}, judge=judge)
    ) == "unclear"
    # A failed exact check is still a failure.
    assert evaluate.answer_status(
        _run({"points": ["one"], "contains": ["x"]}, judge=judge)
    ) == "wrong"


def test_parse_verdicts_reads_json_with_surrounding_text():
    reply = """Here you go:
```json
[{"point": 2, "met": false}, {"point": 1, "met": true, "reason": "said"}]
```"""

    assert evaluate.parse_verdicts(reply, ["a", "b"]) == [
        {"point": "a", "met": True, "reason": "said"},
        {"point": "b", "met": False, "reason": ""},
    ]


@pytest.mark.parametrize(
    "reply",
    [
        "", None, "yes", "[]", "[1]",
        '[{"point": 1, "met": "yes"}]',
        '[{"point": 2, "met": true}]',
    ],
)
def test_parse_verdicts_rejects_incomplete_replies(reply):
    with pytest.raises(ValueError):
        evaluate.parse_verdicts(reply, ["a"])


@pytest.mark.parametrize(
    "text, message",
    [
        ("- {id: a, question: Q, contain: [x]}", "Unknown keys"),
        ("- {id: a, question: Q, sources: [{link: x}]}", "Unknown keys"),
        ("- {id: a, question: Q}\n- {id: a, question: Q}", "Duplicate"),
        ("- {id: a, question: Q, sources: [/doc/x/]}", "full address"),
        (
            "- {id: a, question: Q, sources: [[{url: /doc/x/}]]}",
            "full address",
        ),
        ("- {id: a}", "needs an id and a question"),
    ],
)
def test_load_questions_rejects_mistakes(tmp_path, text, message):
    path = tmp_path / "questions.yaml"
    path.write_text(text)

    with pytest.raises(ValueError, match=message):
        evaluate.load_questions(path)


def test_example_questions_are_valid():
    path = evaluate.ROOT / "config" / "eval_questions.example.yaml"

    assert evaluate.load_questions(path)


def _render(function, *args):
    console = Console(width=100, file=io.StringIO())
    function(console, *args)
    return console.file.getvalue()


def test_details_keep_placeholders_and_group_passages_by_page():
    result = _run(
        {"sources": [SUMMARY_2026], "note": "check [this]"},
        lambda question, limit: {
            "answer": "Run **ssh** <user>@<host> [S1]\n\n`cat <file>`",
            "sources": [
                {**SOURCES[1], "source_id": "S1"},
                {**SOURCES[0], "source_id": "S2"},
                {
                    **SOURCES[1], "source_id": "S3",
                    "incident_date": None, "undated_year": 2026,
                },
            ],
        },
    )

    output = _render(evaluate.print_details, result)

    assert "Run ssh <user>@<host> [S1]" in output
    assert "cat <file>" in output
    assert "check [this]" in output
    assert "S1 (2026-02-12), S3 (2026, undated)" in output
    # Once as the expected page, and once in the list of sources.
    assert output.count(SUMMARY_2026) == 2


def test_summary_lists_missing_pages_and_totals():
    output = _render(evaluate.print_summary, [
        _run({"sources": [SUMMARY_2026], "contains": ["mask"]}),
        {**_run({}), "id": "open"},
    ])

    assert f"not retrieved: {SUMMARY_2026}" in " ".join(output.split())
    assert "Pages used:      0 of 1" in output
    assert "Answers correct: 1 of 1" in output
    assert "Not scored yet: open" in output


def test_compare_reports_changes():
    def run(label, contains):
        return {
            "label": label, "chat_model": label, "judge_model": "m",
            "limit": 5, "results": [_run({"contains": [contains]})],
        }

    output = _render(evaluate.compare, run("old", "x"), run("new", "mask"))

    assert "better in new: 1, worse: 0" in output
    assert "different chat_model (old, new)" in output


def test_load_run_rejects_earlier_format(tmp_path):
    path = tmp_path / "run.json"
    path.write_text('{"results": []}')

    with pytest.raises(SystemExit, match="run the evaluation again"):
        evaluate.load_run(path)


def test_twiki_view_and_viewauth_are_the_same_page():
    pages = evaluate.score_retrieval(
        {"sources": ["https://twiki.cern.ch/twiki/bin/viewauth/CMS/Topic"]},
        [{"document_url": "https://twiki.cern.ch/twiki/bin/view/CMS/Topic"}],
    )

    assert pages[0]["rank"] == 1


@pytest.mark.parametrize(
    "expected, reason",
    [
        ("https://example.org/known/", "in the database, but not retrieved"),
        (
            "https://example.org/unknown/",
            "NOT IN THE DATABASE, so it was not crawled or processed",
        ),
        (
            "https://example.org/new/known/",
            "similar: https://example.org/known/",
        ),
        (
            {"url": SUMMARY_2026, "text": "missing words"},
            "page retrieved, but not the expected passage",
        ),
    ],
)
def test_missing_pages_are_explained(expected, reason):
    pages = evaluate.score_retrieval(
        {"sources": [expected]}, SOURCES,
        ["https://example.org/known/", SUMMARY_2025, SUMMARY_2026],
    )

    assert pages[0]["rank"] == 0
    assert reason in pages[0]["reason"]


@pytest.mark.parametrize("met, status", [(True, "ok"), (False, "wrong")])
def test_accepted_answer_is_enough_to_score(met, status):
    result = evaluate.run_question(
        lambda question, limit: {"answer": "New", "sources": []},
        None,
        {"id": "q", "question": "Q?"},
        5,
        compare_with=lambda question, answer: [
            {"point": "Agrees", "met": met, "reason": "why"}
        ],
    )

    assert evaluate.answer_status(result) == status


def test_accept_adds_answers_and_keeps_others(tmp_path):
    path = tmp_path / "accepted.yaml"
    path.write_text("other: Kept\n")
    answer = "Run `x`:\n\n- **é** <host> [S1]"

    evaluate.accept({"results": [{"id": "q", "answer": answer}]}, ["q"], path)

    assert evaluate.load_accepted(path) == {"other": "Kept", "q": answer}


@pytest.mark.parametrize("name", ["missing", "failed"])
def test_accept_rejects_unusable_answers(tmp_path, name):
    path = tmp_path / "accepted.yaml"

    with pytest.raises(ValueError, match=name):
        evaluate.accept(
            {"results": [{"id": "failed", "answer": ""}]}, [name], path
        )
    assert not path.exists()


def test_details_show_passed_exact_checks():
    result = _run({
        "contains": [["no", "not", "mask"]], "excludes": ["power cycle"],
    })

    output = _render(evaluate.print_details, result)

    # Shows which word was found, so that an accidental match is noticed.
    assert 'Answer contains "mask"' in output
    assert 'Answer does not mention "power cycle"' in output


@pytest.mark.parametrize(
    "prompt", [evaluate.JUDGE_PROMPT, evaluate.ACCEPTED_PROMPT]
)
def test_judge_gives_its_reason_before_its_verdict(prompt):
    # An LLM that writes the verdict first only justifies it afterwards.
    assert prompt.index('"reason"') < prompt.index('"met"')


def test_find_run_returns_newest_run_with_exactly_this_label(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    for name in (
        "20261224-101229-top5", "20261224-113000-top5",
        "20261224-120000-not-top5", "20261224-101550-my-top10",
    ):
        (tmp_path / f"{name}.json").write_text("{}")

    assert evaluate.find_run("top5").stem == "20261224-113000-top5"
    assert evaluate.find_run("my top10").stem == "20261224-101550-my-top10"

    path = tmp_path / "20261224-101229-top5.json"
    assert evaluate.find_run(str(path)) == path

    with pytest.raises(SystemExit, match="Labels in .*: my-top10, not-top5"):
        evaluate.find_run("top50")


def test_saved_answers_can_be_scored_again():
    first = _run({"contains": ["power cycle"]})
    again = _run({"contains": ["mask"]}, evaluate.saved_ask(first))

    assert evaluate.answer_status(first) == "wrong"
    assert evaluate.answer_status(again) == "ok"
    assert (again["answer"], again["method"]) == ("Mask it", "general")
