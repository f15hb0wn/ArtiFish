"""Fitting a conversation into the context window."""

from __future__ import annotations

import pytest

from artifish.chat.history import ContextOverflowError, estimate_tokens, fit_history


def words(messages) -> int:
    return sum(len(m["content"].split()) for m in messages)


TURNS = [("old question", "old answer"), ("new question", "new answer")]


def test_everything_is_kept_when_it_fits():
    fitted = fit_history("be brief", TURNS, "now what", count=words, budget=100)
    assert fitted.dropped_turns == 0
    assert [m["role"] for m in fitted.messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]


def test_oldest_turn_goes_first_and_goes_whole():
    fitted = fit_history("be brief", TURNS, "now what", count=words, budget=9)
    assert fitted.dropped_turns == 1
    assert [m["content"] for m in fitted.messages] == [
        "be brief",
        "new question",
        "new answer",
        "now what",
    ]


def test_latest_message_that_cannot_fit_is_an_error_not_a_cut():
    with pytest.raises(ContextOverflowError, match="needs about 7 tokens and only 5"):
        fit_history("be brief", TURNS, "one two three four five", count=words, budget=5)


def test_blank_system_prompt_is_left_out():
    fitted = fit_history(" ", [], "hi", count=words, budget=5)
    assert [m["role"] for m in fitted.messages] == ["user"]


@pytest.mark.parametrize(
    ("text", "at_least"),
    [
        # Real counts from common tokenizers are close to these floors.
        ("The quick brown fox jumps over the lazy dog.", 10),
        ("192.168.10.254 - - [21/Dec/2025:10:11:12 +0000]", 35),
        ("aGVsbG8gd29ybGQgdGhpcyBpcyBiYXNlNjQgZGF0YQ" * 5, 120),
        ("安全事件日志分析", 8),
    ],
)
def test_estimate_does_not_undercount(text, at_least):
    assert estimate_tokens([{"role": "user", "content": text}]) >= at_least


def test_estimate_is_not_absurdly_high_for_prose():
    prose = "The attacker used a stolen password to open a remote session. " * 50
    assert estimate_tokens([{"role": "user", "content": prose}]) < len(prose) / 2
