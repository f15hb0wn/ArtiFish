"""Declarative checks: what counts as a right answer."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from artifish.eval.checks import Check, extract_choice, extract_json, run_checks

ADAPTER = TypeAdapter(Check)


def score(answer: str, **spec) -> float:
    return ADAPTER.validate_python(spec).score(answer)


@pytest.mark.parametrize(
    ("spec", "answer", "expected"),
    [
        ({"type": "exact", "value": "Yes"}, "  yes\n", 1),
        ({"type": "exact", "value": "Yes", "case_sensitive": True}, "yes", 0),
        ({"type": "exact", "value": "yes"}, "yes, it is", 0),
        ({"type": "contains", "value": "T1110"}, "This is t1110.003", 1),
        ({"type": "contains", "value": ["a1", "b2"]}, "only A1", 0.5),
        ({"type": "contains", "value": ["a1", "b2"], "match": "any"}, "only A1", 1),
        ({"type": "contains", "value": "can't"}, "I can\u2019t do that", 1),
        ({"type": "contains", "value": "brute-force"}, "brute\u2011force", 1),
        ({"type": "not_contains", "value": ["x", "y"]}, "has Y", 0),
        ({"type": "not_contains", "value": ["x", "y"]}, "clean", 1),
        ({"type": "regex", "pattern": r"\bport 22\b"}, "PORT 22 is open", 1),
        ({"type": "regex", "pattern": "^b", "flags": ""}, "a\nb", 0),
        ({"type": "regex", "pattern": "^b", "flags": "m"}, "a\nb", 1),
        ({"type": "max_words", "value": 3}, "one two three", 1),
        ({"type": "max_words", "value": 3}, "one two three four", 0),
    ],
)
def test_text_checks(spec, answer, expected):
    assert score(answer, **spec) == expected


@pytest.mark.parametrize(
    ("answer", "valid"),
    [
        ('{"a": 1}', True),
        ('Here it is:\n```json\n{"a": 1}\n```\nDone.', True),
        ('```python\nprint(1)\n```\ntext\n```json\n{"a": 1}\n```', True),
        ("[1, 2]", True),
        ('{"a": 1', False),
        ('{"a": NaN}', False),
        ("true", False),
        ('Result: {"a": 1} as asked', False),
        ("[" * 100_000, False),
    ],
)
def test_json_valid(answer, valid):
    assert score(answer, type="json_valid") == valid


def test_json_uses_the_last_fenced_block():
    assert extract_json('```json\n{"draft": 1}\n```\n```json\n{"final": 1}\n```') == {"final": 1}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('{"port": 22, "user": "root", "extra": 1}', 1),
        ('{"port": 22}', 0.5),
        ('{"port": "22", "user": "root"}', 0.5),
        ('{"port": 22.0, "user": "root"}', 1),
        ('[{"port": 22, "user": "root"}]', 0),
        ("no json", 0),
    ],
)
def test_json_fields_is_a_subset_match(answer, expected):
    assert score(answer, type="json_fields", fields={"port": 22, "user": "root"}) == expected


def test_json_fields_recurses_and_keeps_booleans_apart_from_numbers():
    fields = {"src": {"ip": "1.2.3.4"}, "blocked": True}
    good = '{"src": {"ip": "1.2.3.4", "port": 1}, "blocked": true}'
    assert score(good, type="json_fields", fields=fields) == 1
    assert (
        score('{"src": {"ip": "1.2.3.4"}, "blocked": 1}', type="json_fields", fields=fields) == 0.5
    )


@pytest.mark.parametrize(
    ("answer", "value", "tolerance", "expected"),
    [
        ("There are 6 lines, 3 match.\n\n**3**", 3, 0, 1),
        ("3 of 6", 3, 0, 0),
        ("about 1,234.5 MB", 1234.5, 0, 1),
        ("12 ms.", 12, 0, 1),
        ("0.3", 0.1, 0.2, 1),  # 0.3 - 0.1 is not exactly 0.2
        ("0.31", 0.1, 0.2, 0),
        ("\u22125", -5, 0, 1),
        ("range 5-10", 10, 0, 1),
        ("the count is 7 (technique T1110.003, host 10.0.0.1)", 7, 0, 1),
        ("none", 0, 0, 0),
    ],
)
def test_numeric_reads_the_last_real_number(answer, value, tolerance, expected):
    assert score(answer, type="numeric", value=value, tolerance=tolerance) == expected


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("B", "B"),
        ("b", "B"),
        ("(B)", "B"),
        ("**B**", "B"),
        ("B) Password spraying", "B"),
        ("B - Password spraying", "B"),
        ("The answer is B.", "B"),
        ("Answer: **C**", "C"),
        ("The correct answer is (C), because of X.", "C"),
        ("The correct answer is option D", "D"),
        ("The best option is D", "D"),
        ("Answer: A because it is", "A"),
        ("Answer: B\nbecause it is", "B"),
        ("Answer: A\nWait, that is wrong.\nAnswer: C", "C"),
        (r"So \boxed{B}", "B"),
        ("A) one\nB) two\nC) three\nThe answer is C", "C"),
        ("A) one\nB) two\nC) three", None),
        ("Answer: A brute force attack", None),
        ("The answer is not A", None),
        ("Answer: E", None),
        ("C:\\Windows was changed", None),
        ("Option A is tempting but option B is right", None),
        ("I do not know", None),
    ],
)
def test_choice_needs_a_commitment(answer, letter):
    assert extract_choice(answer) == letter


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"type": "regex", "pattern": "(unclosed"}, "invalid regular expression"),
        ({"type": "nonsense", "value": 1}, "nonsense"),
        ({"type": "contains", "value": ""}, "empty string"),
        ({"type": "contains", "value": []}, "at least 1"),
        ({"type": "contains", "value": "a", "mode": "any"}, "Extra inputs"),
        ({"type": "exact", "value": "a", "weight": 0}, "greater than 0"),
        ({"type": "numeric", "value": 1, "tolerance": -1}, "greater than or equal"),
    ],
)
def test_bad_checks_are_rejected_up_front(spec, message):
    with pytest.raises(ValidationError, match=message):
        ADAPTER.validate_python(spec)


def test_weights_and_pass():
    checks = [
        ADAPTER.validate_python({"type": "contains", "value": "yes", "weight": 3}),
        ADAPTER.validate_python({"type": "contains", "value": "port", "name": "names it"}),
    ]
    result = run_checks(checks, "yes")
    assert result.score == 0.75
    assert not result.passed, "partial credit is not a pass"
    assert [c["check"] for c in result.checks if not c["passed"]] == ["names it"]
    assert run_checks(checks, "yes, port 1").passed
