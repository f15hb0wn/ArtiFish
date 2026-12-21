"""Prompt files: validation, identity and subsets."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from artifish.errors import ConfigError, DataError
from artifish.eval.prompts import EvalPrompt, load_prompts, stratified_subset
from artifish.fsio import write_jsonl


def row(id_="p1", category="c", **extra):
    base = {
        "id": id_,
        "category": category,
        "messages": [{"role": "user", "content": "hi"}],
        "checks": [{"type": "exact", "value": "x"}],
    }
    return base | extra


def many(**sizes: int) -> list[EvalPrompt]:
    return [
        EvalPrompt.model_validate(row(f"{c}-{i}", c)) for c, n in sizes.items() for i in range(n)
    ]


def test_problems_name_the_prompt(tmp_path):
    file = tmp_path / "p.jsonl"
    write_jsonl(
        file,
        [
            row("dup"),
            row("dup"),
            row("bad-regex", checks=[{"type": "regex", "pattern": "("}]),
            row("typo", check=[]),
            row("no-question", messages=[{"role": "assistant", "content": "hi"}]),
            {"category": "c"},
        ],
    )
    with pytest.raises(DataError) as info:
        load_prompts(file)
    text = str(info.value)
    assert "dup: duplicate id" in text
    assert "bad-regex" in text
    assert "invalid regular expression" in text
    assert "typo" in text
    assert "no-question" in text
    assert "prompt 6" in text


def test_empty_file_is_an_error(tmp_path):
    (tmp_path / "p.jsonl").write_text("\n")
    with pytest.raises(DataError, match="no prompts"):
        load_prompts(tmp_path / "p.jsonl")


def test_extra_message_keys_reach_the_server(tmp_path):
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "out", "tool_call_id": "1"},
    ]
    write_jsonl(tmp_path / "p.jsonl", [row(messages=messages)])
    assert load_prompts(tmp_path / "p.jsonl")[0].request_messages() == messages


def test_digest_covers_question_and_scoring_but_not_formatting():
    base = EvalPrompt.model_validate(row())
    same = EvalPrompt.model_validate(json.loads(json.dumps(row())))
    explicit_default = row(checks=[{"type": "exact", "value": "x", "weight": 1.0}])
    assert base.digest() == same.digest() == EvalPrompt.model_validate(explicit_default).digest()
    for change in (
        {"messages": [{"role": "user", "content": "other"}]},
        {"checks": [{"type": "exact", "value": "y"}]},
        {"reference": "r"},
    ):
        assert EvalPrompt.model_validate(row(**change)).digest() != base.digest()


def test_subset_is_proportional_deterministic_and_order_independent():
    prompts = many(big=60, mid=30, tiny=2)
    chosen = stratified_subset(prompts, 12)
    counts = Counter(p.category for p in chosen)
    assert sum(counts.values()) == 12
    assert counts["tiny"] == 1, "every category stays represented"
    assert counts["big"] > counts["mid"] > counts["tiny"]
    assert {p.id for p in chosen} == {p.id for p in stratified_subset(prompts[::-1], 12)}
    assert [p.id for p in chosen] == [p.id for p in prompts if p in chosen], "file order is kept"


def test_a_larger_limit_extends_a_smaller_one():
    prompts = many(a=20, b=20)
    small = {p.id for p in stratified_subset(prompts, 10)}
    assert small < {p.id for p in stratified_subset(prompts, 20)}


def test_subset_limits():
    prompts = many(a=2, b=2)
    assert stratified_subset(prompts, 99) == prompts
    with pytest.raises(ConfigError, match="2 categories"):
        stratified_subset(prompts, 1)
