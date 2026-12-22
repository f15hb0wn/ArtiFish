"""Deduplication, balancing, splitting and statistics."""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys
from collections import Counter

import pytest

from artifish.data import dedup as dedup_module
from artifish.data.balance import balance
from artifish.data.dedup import dedup, similar_prompts
from artifish.data.schema import family_of
from artifish.data.split import split
from artifish.data.stats import compute_stats, render_stats
from artifish.errors import ConfigError, DataError

WORDS = [f"w{i}" for i in range(5000)]


def example(user: str, answer: str = "ok", family: str = "f", system: str = "", **meta) -> dict:
    messages = [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return {"messages": messages, "meta": {"family": family, **meta}}


def text(rng: random.Random, words: int = 40) -> str:
    return " ".join(rng.choices(WORDS, k=words))


def families(**sizes: int) -> list[dict]:
    rng = random.Random(1)
    return [example(text(rng), text(rng, 5), f) for f, n in sizes.items() for _ in range(n)]


# --- dedup ------------------------------------------------------------------------


def test_exact_and_near_duplicates_are_dropped_first_one_kept():
    rng = random.Random(3)
    base = text(rng, 60)
    rows = [
        example(base, "same answer here"),
        example(text(rng, 60), "same answer here"),
        example(f"  {base}\n", "same answer here"),
        example(f"{base} extra", "same answer here"),
    ]
    result = dedup(rows)
    assert result.kept == rows[:2]
    assert (result.exact, result.near) == (1, 1)
    assert result.dropped == [(2, 0), (3, 0)]


def test_a_shared_system_prompt_does_not_make_rows_alike():
    rng = random.Random(4)
    system = text(rng, 400)
    rows = [example(text(rng, 10), text(rng, 5), system=system) for _ in range(20)]
    assert len(dedup(rows).kept) == 20


def test_a_different_system_prompt_does_not_hide_a_duplicate():
    rows = [example("what is this log", "a log", system=s) for s in ("one", "two")]
    assert dedup(rows).exact == 1


def test_same_long_prompt_with_another_verdict_is_kept():
    prompt = text(random.Random(5), 300)
    rows = [example(prompt, "malicious"), example(prompt, "benign")]
    assert len(dedup(rows).kept) == 2


def test_code_that_differs_in_an_operator_is_kept():
    rows = [example("add", "return a + b"), example("add", "return a - b")]
    assert len(dedup(rows).kept) == 2


def test_tool_calls_count_as_content():
    rows = [example("block it") for _ in range(2)]
    for row, ip in zip(rows, ("a", "b"), strict=True):
        row["messages"][1] = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "block", "arguments": ip}}],
        }
    assert len(dedup(rows).kept) == 2


def test_threshold_is_the_true_jaccard_similarity():
    base = [f"t{i}" for i in range(102)]  # 100 shingles
    changed = [*base[:-10], *(f"x{i}" for i in range(10))]  # 90 shared of 110: 0.818
    rows = [example(" ".join(base)), example(" ".join(changed))]
    assert len(dedup(rows, threshold=0.81).kept) == 1
    assert len(dedup(rows, threshold=0.83).kept) == 2


def test_hashing_finds_what_comparing_all_pairs_finds():
    rng = random.Random(6)
    rows = []
    for _ in range(40):
        words = text(rng, 60).split()
        rows.append(example(" ".join(words)))
        for edits in (1, 3, 6):
            copy = list(words)
            for i in rng.sample(range(60), edits):
                copy[i] = "edited"
            rows.append(example(" ".join(copy)))

    def shingles(row):
        words = row["messages"][0]["content"].split()
        return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}

    sets = [shingles(r) for r in rows]
    truth = {
        (i, j)
        for i, j in itertools.combinations(range(len(rows)), 2)
        if len(sets[i] & sets[j]) / len(sets[i] | sets[j]) >= 0.85
    }
    assert truth
    assert set(similar_prompts(rows)) == truth


def test_unrelated_rows_are_hardly_ever_compared(monkeypatch):
    compared = []
    real = dedup_module._similar
    monkeypatch.setattr(dedup_module, "_similar", lambda *a: compared.append(1) or real(*a))
    rng = random.Random(7)
    assert len(dedup([example(text(rng, 20), text(rng, 5)) for _ in range(600)]).kept) == 600
    assert len(compared) < 600, "there are 179,700 pairs"


@pytest.mark.parametrize("threshold", [0, -1, 1.1])
def test_bad_threshold(threshold):
    with pytest.raises(ConfigError):
        dedup([], threshold=threshold)


# --- balance -----------------------------------------------------------------------


@pytest.mark.parametrize("cap", [0.25, 0.29, 0.3, 0.5, 1.0])
@pytest.mark.parametrize(
    "sizes", [(100, 5, 5, 5, 5), (7, 7, 7, 7), (1, 1, 1, 90), (50, 40, 3, 2, 1, 1)]
)
def test_share_of_the_result_is_capped_and_no_more_is_dropped_than_needed(sizes, cap):
    rows = families(**{f"f{i}": n for i, n in enumerate(sizes)})
    after = Counter(family_of(e) for e in balance(rows, cap=cap).kept)
    total = after.total()
    assert max(after.values()) <= cap * total + 1e-9
    # The largest feasible total, found by trying them all.
    best = max(
        t for t in range(sum(sizes) + 1) if sum(min(n, int(cap * t + 1e-9)) for n in sizes) >= t
    )
    assert total == best


def test_too_few_families_for_the_cap():
    with pytest.raises(DataError, match=r"at least 4 families .* has 3.*0\.34"):
        balance(families(a=5, b=5, c=5), cap=0.25)
    assert len(balance(families(a=5, b=5, c=5), cap=0.34).kept) == 15


def test_balance_is_deterministic_and_keeps_order():
    rows = families(a=50, b=10, c=10, d=10, e=10)
    first = balance(rows, seed=1).kept
    assert first == balance(rows, seed=1).kept
    assert first != balance(rows, seed=2).kept
    positions = [rows.index(e) for e in first]
    assert positions == sorted(positions)


def test_bad_cap_and_empty_input():
    with pytest.raises(ConfigError):
        balance([], cap=0)
    assert balance([]).kept == []


# --- split -------------------------------------------------------------------------


def test_split_is_stratified_and_complete():
    rows = families(big=200, small=50)
    result = split(rows, eval_fraction=0.1)
    assert Counter(family_of(e) for e in result.evaluation) == {"big": 20, "small": 5}
    assert len(result.train) == 225
    assert not {json.dumps(e) for e in result.train} & {json.dumps(e) for e in result.evaluation}
    assert result.not_evaluated == []


def test_related_rows_never_straddle():
    rng = random.Random(8)
    rows = []
    for n in range(60):
        prompt = text(rng, 50)
        rows += [
            example(prompt, "first", "a", n=n),
            example(prompt.upper(), "second", "b", n=n),  # the same prompt in another family
            example(f"{prompt} trailing", "third", "a", n=n),  # nearly the same
            example(text(rng), "fourth", "b", n=n, source=f"record{n}"),
            example(text(rng), "fifth", "a", n=n, source=f"record{n}"),
        ]
    result = split(rows, eval_fraction=0.2)

    def groups(part, answers):
        return {e["meta"]["n"] for e in part if e["messages"][1]["content"] in answers}

    for answers in ({"first", "second", "third"}, {"fourth", "fifth"}):
        held_out = groups(result.evaluation, answers)
        assert held_out
        assert not held_out & groups(result.train, answers)
    assert 50 <= len(result.evaluation) <= 70


def test_split_reports_families_it_cannot_evaluate():
    rows = families(a=40)
    rows += [example("one and only prompt", f"answer {i}", "same") for i in range(10)]
    assert split(rows).not_evaluated == ["same"]


def test_split_refuses_when_everything_is_related():
    rows = [example("same prompt", f"answer {i}") for i in range(10)]
    with pytest.raises(DataError, match=r"1 group"):
        split(rows)


@pytest.mark.parametrize("fraction", [0, 0.6, 1])
def test_bad_fraction(fraction):
    with pytest.raises(ConfigError):
        split(families(a=5), eval_fraction=fraction)


SCRIPT = """
import json, random, sys
from artifish.data.dedup import dedup
from artifish.data.split import split
rng = random.Random(9)
rows = []
for i in range(80):
    words = [f"w{rng.randrange(900)}" for _ in range(30)]
    for tail in ("", " x"):
        turns = [("user", " ".join(words) + tail), ("assistant", "ok")]
        rows.append({"messages": [{"role": r, "content": c} for r, c in turns]})
result = split(rows, seed=3)
print(json.dumps([dedup(rows).dropped, result.evaluation]))
"""


def test_results_do_not_depend_on_the_process():
    outputs = {
        subprocess.run(
            [sys.executable, "-c", SCRIPT],
            env={"PYTHONHASHSEED": seed, "PYTHONPATH": ":".join(sys.path)},
            capture_output=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


# --- stats -------------------------------------------------------------------------


def test_stats():
    rows = families(a=3, b=1)
    rows.append(rows[0])
    stats = compute_stats(rows)
    assert stats["examples"] == 5
    assert stats["families"] == {"a": 4, "b": 1}
    assert stats["largest_family_share"] == 0.8
    assert stats["roles"] == {"assistant": 5, "user": 5}
    assert stats["duplicates"] == {"exact": 1, "near": 0}
    lengths = [sum(len(m["content"]) for m in r["messages"]) for r in rows]
    assert stats["characters"]["example"]["max"] == max(lengths)
    assert stats["characters"]["example"]["p50"] == sorted(lengths)[2]
    shown = render_stats(stats)
    assert "80.0%" in shown
    assert "exact 1" in shown
