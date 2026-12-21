"""Which characters are trained on, for the shapes chat templates come in.

The templates here are plain functions, so these tests need no tokenizer.
"""

from __future__ import annotations

import random

import pytest

from artifish.errors import ConfigError
from artifish.train.masking import IGNORE_INDEX, Row, assistant_texts, pack_rows

SYSTEM = {"role": "system", "content": "sys"}
Q1, A1 = {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}
Q2, A2 = {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}


def turn(role: str, text: str) -> str:
    return f"<s>{role}\n{text}<e>\n"


def plain(messages, gen):
    return "".join(turn(m["role"], m["content"]) for m in messages) + "<s>assistant\n" * gen


def rewriting(messages, gen):
    """Adds an empty think block to the final answer only."""
    out = ""
    for m in messages:
        last_answer = m is messages[-1] and m["role"] == "assistant"
        out += turn(m["role"], ("<think>\n\n</think>\n\n" if last_answer else "") + m["content"])
    return out + "<s>assistant\n" * gen


def primed(messages, gen):
    """Opens the block in the prompt and drops the reasoning from the rendering."""
    answers = [{**m, "content": m["content"].split("</think>")[-1]} for m in messages]
    return plain(answers, False) + "<s>assistant\n<think>\n" * gen


def learned(messages, render, *, stops=("<e>",), eos="<e>"):
    texts = assistant_texts(messages, render, stop_tokens=stops, eos_token=eos)
    return [(t.text, [t.text[a:b] for a, b in t.spans]) for t in texts]


def test_every_answer_and_its_stop_token_is_learned():
    messages = [SYSTEM, Q1, A1, Q2, A2]
    assert learned(messages, plain) == [(plain(messages, False), ["a1<e>", "a2<e>"])]


def test_identical_user_text_is_not_mistaken_for_the_answer():
    messages = [{"role": "user", "content": "a1"}, A1]
    text = plain(messages, False)
    [item] = assistant_texts(messages, plain, stop_tokens=["<e>"], eos_token="<e>")
    assert item.spans == ((text.rindex("a1"), text.rindex("a1") + len("a1<e>")),)


def test_rewritten_history_is_split_into_what_was_really_generated():
    result = learned([Q1, A1, Q2, A2], rewriting)
    empty = "<think>\n\n</think>\n\n"
    assert result == [
        (rewriting([Q1, A1], False), [f"{empty}a1<e>"]),
        (rewriting([Q1, A1, Q2, A2], False), [f"{empty}a2<e>"]),
    ]
    # The context of the second answer is what a server would send for it.
    assert result[1][0].startswith(rewriting([Q1, A1, Q2], True))


def test_primed_reasoning_is_completed_and_closed():
    messages = [Q1, {"role": "assistant", "content": "<think>because</think>a1"}]
    [(text, spans)] = learned(messages, primed)
    assert text.startswith(primed([Q1], True))
    assert spans == ["because\n</think>\n\na1<e>"]


def test_primed_prompt_without_reasoning_closes_the_block():
    [(text, spans)] = learned([Q1, A1], primed)
    assert text == primed([Q1], True) + "\n</think>\n\na1<e>\n"
    assert spans == ["\n</think>\n\na1<e>"]


def test_prompt_with_an_already_closed_block():
    def closed(messages, gen):
        return plain(messages, False) + "<s>assistant\n<think>\n\n</think>\n\n" * gen

    assert learned([Q1, A1], closed) == [(closed([Q1], True) + "a1<e>\n", ["a1<e>"])]


def test_template_that_never_closes_a_turn_gets_the_eos_token():
    def open_ended(messages, gen):
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]" * gen

    result = learned([Q1, A1, Q2, A2], open_ended, eos="<eos>")
    assert [spans for _, spans in result] == [["a1<eos>"], ["a2<eos>"]]
    assert "<eos>" not in result[1][0][: -len("a2<eos>")], "history must stay as it is served"
    with pytest.raises(ConfigError, match="never learn to stop"):
        learned([Q1, A1], open_ended, eos=None)


def test_inconsistent_template_is_refused():
    def inconsistent(messages, gen):
        return plain(messages, False) + "<s>bot\n" * gen

    with pytest.raises(ConfigError, match="generation prompt"):
        learned([Q1, A1], inconsistent)


def test_channel_notation_for_switched_off_reasoning():
    def channel(messages, gen):
        return plain(messages, False) + "<s>assistant\n<|channel>thought\n<channel|>" * gen

    [(text, spans)] = learned([Q1, A1], channel)
    assert text.startswith(channel([Q1], True))
    assert spans == ["a1<e>"]


def test_primed_prompt_when_history_keeps_only_the_closing_tag():
    def closing_only(messages, gen):
        out = ""
        for m in messages:
            mark = "</think>" if m["role"] == "assistant" else ""
            out += turn(m["role"], mark + m["content"])
        return out + "<s>assistant\n<think>" * gen

    [(text, spans)] = learned([Q1, A1], closing_only)
    assert text.startswith(closing_only([Q1], True))
    assert spans == ["</think>a1<e>"]


def test_template_that_drops_plain_text_is_refused():
    def parts_only(messages, gen):
        return "".join(turn(m["role"], "") for m in messages) + "<s>assistant\n" * gen

    with pytest.raises(ConfigError, match="does not render the text"):
        learned([Q1, A1], parts_only)


def test_packing_keeps_every_row_and_the_limit():
    rng = random.Random(1)
    rows = []
    for number in range(300):
        size = rng.randint(1, 50)
        rows.append(Row([number] * size, [IGNORE_INDEX] * size, size))
    bins = pack_rows(rows, 50)
    assert all(sum(len(r.input_ids) for r in b) <= 50 for b in bins)
    assert sorted(r.input_ids[0] for b in bins for r in b) == list(range(300))
    assert len(bins) < 1.1 * sum(len(r.input_ids) for r in rows) / 50


def test_first_token_does_not_count_as_trainable():
    assert Row([5], [5], 1).trainable == 0
    assert Row([5, 6], [5, 6], 2).trainable == 1
