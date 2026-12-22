"""Example checks, dataset loading and CSV conversion."""

from __future__ import annotations

import csv
import json

import pytest

from artifish.data.schema import (
    family_of,
    from_instruction,
    load_examples,
    read_examples,
    validate_example,
)
from artifish.errors import DataError


def turns(*items) -> dict:
    return {"messages": [{"role": r, "content": c} for r, c in items]}


CALL = {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "function": {}}]}


@pytest.mark.parametrize(
    "row",
    [
        turns(("user", "q"), ("assistant", "a")),
        turns(
            ("system", "s"), ("user", "q"), ("assistant", "a"), ("user", "r"), ("assistant", "b")
        ),
        {
            "messages": [
                {"role": "user", "content": "q"},
                CALL,
                {"role": "tool", "content": "r", "tool_call_id": "a", "name": "f"},
                {"role": "tool", "content": "r2"},
                {"role": "assistant", "content": "done"},
            ]
        },
        {"messages": [{"role": "user", "content": "q"}, CALL]},
    ],
)
def test_valid_conversations(row):
    assert validate_example(row) == []


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ("text", "not an object"),
        ({}, "non-empty list"),
        ({"messages": []}, "non-empty list"),
        ({"messages": ["x"]}, "is not an object"),
        (turns(("human", "q"), ("assistant", "a")), "unknown role"),
        (turns(("user", " \n"), ("assistant", "a")), "user content is empty"),
        (turns(("user", "q"), ("assistant", "")), "assistant content is empty"),
        (turns(("user", "q"), ("assistant", 3)), "must be a string"),
        (turns(("user", "q\ud800"), ("assistant", "a")), "surrogate"),
        ({**turns(("user", "q"), ("assistant", "a")), "x": ["\ud800"]}, "surrogate"),
        ({**turns(("user", "q"), ("assistant", "a")), "tools": "[]"}, "'tools' must be"),
        ({**turns(("user", "q"), ("assistant", "a")), "tools": ["f"]}, "'tools' must be"),
        (turns(("user", "q"), ("system", "s"), ("assistant", "a")), "only come first"),
        (turns(("user", "q")), "last turn"),
        (turns(("system", "s"), ("assistant", "a")), "no user turn"),
        (turns(("assistant", "a"), ("user", "q"), ("assistant", "a")), "start with a user"),
        (turns(("user", "q"), ("user", "r"), ("assistant", "a")), "user turn directly after user"),
        (turns(("user", "q"), ("assistant", "a"), ("assistant", "b")), "directly after assistant"),
        (turns(("user", "q"), ("tool", "r"), ("assistant", "a")), "must follow an assistant"),
        (
            turns(("user", "q"), ("assistant", "a"), ("tool", "r"), ("assistant", "a")),
            "must follow an assistant",
        ),
        (
            {"messages": [{"role": "user", "content": "q", "tool_calls": [{}]}, CALL]},
            "only assistant turns",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": "q"},
                    CALL,
                    {"role": "user", "content": "r"},
                    {"role": "assistant", "content": "a"},
                ]
            },
            "have no result",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": "q"},
                    CALL,
                    {"role": "tool", "content": "r", "tool_call_id": "zz"},
                    {"role": "assistant", "content": "a"},
                ]
            },
            "does not match",
        ),
        ({**turns(("user", "q"), ("assistant", "a")), "meta": {"family": ""}}, "meta.family"),
        ({**turns(("user", "q"), ("assistant", "a")), "meta": []}, "'meta' must be"),
    ],
)
def test_problems_are_named(row, problem):
    assert any(problem in p for p in validate_example(row))


def test_from_instruction_layout():
    row = from_instruction("Explain this", "  indented\nlog", "It is a log", family="f")
    assert row["messages"][0]["content"] == "Explain this\n\n  indented\nlog"
    assert row["messages"][1] == {"role": "assistant", "content": "It is a log"}
    assert row["meta"] == {"family": "f"}
    alone = from_instruction("Say hi", "", "hi", family="f")
    assert alone["messages"][0]["content"] == "Say hi"


def test_family_of_rows_without_meta():
    assert family_of(turns(("user", "q"))) == "unknown"


def test_load_reports_the_first_problems_with_their_rows(tmp_path):
    good = turns(("user", "q"), ("assistant", "a"))
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [good, *[{"messages": []}] * 7]))
    with pytest.raises(DataError, match=r"example 2: .*and 2 more"):
        load_examples(path)


@pytest.mark.parametrize("content", [b"", b"\n\n", b"\xff\xfe{}"])
def test_empty_and_binary_files_are_reported(tmp_path, content):
    path = tmp_path / "d.jsonl"
    path.write_bytes(content)
    with pytest.raises(DataError):
        load_examples(path)


# --- CSV ------------------------------------------------------------------------

AWKWARD = 'a, "b" \\ c\nsecond {"k": "v\\"w"}'


def write_csv(path, rows, header=("instruction", "input_text", "output_text"), **kw):
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, **kw).writerows([header, *rows])


def test_quoted_csv_keeps_every_character(tmp_path):
    path = tmp_path / "d.csv"
    write_csv(path, [("Explain", AWKWARD, AWKWARD)])
    (row,) = load_examples(path)
    assert row["messages"][0]["content"] == f"Explain\n\n{AWKWARD}"
    assert row["messages"][1]["content"] == AWKWARD
    assert row["meta"]["family"] == "explain"


def test_unquoted_files_of_the_old_exporter(tmp_path):
    path = tmp_path / "d.csv"
    write_csv(path, [("Explain", AWKWARD, "x")], quoting=csv.QUOTE_NONE, escapechar="\\")
    with pytest.raises(DataError, match="--backslash-escapes"):
        load_examples(path)
    (row,) = read_examples(path, backslash_escapes=True)
    assert row["messages"][0]["content"] == f"Explain\n\n{AWKWARD}"


def test_family_column_and_override(tmp_path):
    path = tmp_path / "d.csv"
    header = ("instruction", "input_text", "output_text", "family")
    write_csv(path, [("I", "x", "y", "fam"), ("Do It!", "x", "y", "")], header)
    assert [family_of(e) for e in load_examples(path)] == ["fam", "do_it"]
    assert {family_of(e) for e in read_examples(path, family="z")} == {"z"}


def test_csv_with_byte_order_mark(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("\ufeffinstruction,input_text,output_text\r\na,b,c\r\n", encoding="utf-8")
    assert len(load_examples(path)) == 1


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("a,b\n1,2\n", "missing CSV column"),
        ("instruction,input_text,output_text\na,b,\n", "is empty"),
        ('instruction,input_text,output_text\na,b,"c', "invalid CSV"),
        ("instruction,input_text,output_text\na,b\n", "wrong number of columns"),
    ],
)
def test_bad_csv_is_an_error(tmp_path, text, message):
    path = tmp_path / "d.csv"
    path.write_text(text)
    with pytest.raises(DataError, match=message):
        load_examples(path)
