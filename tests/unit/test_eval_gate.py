"""The promotion gate: every condition, and how often noise gets through."""

from __future__ import annotations

import random

import pytest

from artifish.errors import ConfigError, DataError
from artifish.eval.gate import evaluate_gate
from artifish.eval.results import (
    JudgeIdentity,
    RunManifest,
    SamplingSettings,
    ScoredRun,
    ScoreRow,
    load_run,
)
from artifish.fsio import sha256_file, write_json, write_jsonl

FAST = 400


def make_run(path, model, scores, *, samples=1, category=lambda _: "c", judge=None, **settings):
    """A complete run on disk. ``scores`` maps a prompt id to its samples' scores."""
    base = {"max_tokens": 64, "temperature": 0.2, "top_p": 0.95, "seed": 0}
    manifest = RunManifest(
        model=model,
        base_url="http://x/v1",
        status="completed",
        prompts_file="p.jsonl",
        prompts={i: f"digest-{i}" for i in scores},
        samples=samples,
        settings=SamplingSettings(**{**base, **settings}),
        judge=judge,
        artifish_version="1",
        started_at="now",
    )
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / "run.json", manifest.model_dump(mode="json"))
    rows = [
        ScoreRow(
            model=model, id=i, category=category(i), sample=s, score=value, passed=value == 1
        ).model_dump(mode="json")
        for i, values in scores.items()
        for s, value in enumerate(values)
    ]
    write_jsonl(path / "scores.jsonl", rows)
    return load_run(path)


def flat(n, value):
    return {f"p{i}": [value] for i in range(n)}


def failed(result):
    return [c.name for c in result.conditions if not c.passed]


def test_clear_improvement_is_promoted(tmp_path):
    a = make_run(tmp_path / "a", "base", {f"p{i}": [0.5 + (i % 3) / 10] for i in range(20)})
    b = make_run(tmp_path / "b", "cand", {f"p{i}": [0.7 + (i % 3) / 10] for i in range(20)})
    result = evaluate_gate(a, b)
    assert result.promoted
    assert result.verdict == "promoted"
    report = result.to_json()
    assert report["uplift"] == pytest.approx(0.2)
    assert report["uplift_ci"] == pytest.approx([0.2, 0.2])
    assert (report["baseline"], report["candidate"]) == ("base", "cand")
    assert (report["prompts"], report["samples"]) == (20, 1)
    assert report["scores_sha256"]["candidate"] == sha256_file(tmp_path / "b/scores.jsonl")
    assert len(report["reasons"]) == len(result.conditions)
    assert all(r.startswith("pass") for r in report["reasons"])


def test_pairing_finds_a_shift_that_separate_intervals_would_miss(tmp_path):
    # Difficulty varies far more than the effect, so the two intervals overlap.
    rng = random.Random(0)
    base = {f"p{i}": [i / 30 * 0.9] for i in range(30)}
    a = make_run(tmp_path / "a", "a", base)
    b = make_run(
        tmp_path / "b", "b", {i: [v[0] + 0.06 + rng.uniform(-0.03, 0.03)] for i, v in base.items()}
    )
    result = evaluate_gate(a, b)
    assert result.promoted
    assert result.comparison.uplift_ci[0] > 0.04


def test_exactly_the_minimum_uplift_is_enough(tmp_path):
    a = make_run(tmp_path / "a", "a", flat(12, 0.1))
    b = make_run(tmp_path / "b", "b", flat(12, 0.15))  # 0.15 - 0.1 < 0.05 in floating point
    assert evaluate_gate(a, b).promoted


@pytest.mark.parametrize(
    ("deltas", "verdict", "unmet"),
    [
        ([-0.3, -0.2] * 10, "worse", {"uplift is real", "uplift is large enough"}),
        ([0.4, -0.3] * 10, "inconclusive", {"uplift is real"}),
        ([0.0] * 20, "inconclusive", {"uplift is real", "uplift is large enough"}),
        ([0.02, 0.03] * 10, "insufficient", {"uplift is large enough"}),
        ([0.3] * 9, "inconclusive", {"enough prompts"}),
    ],
)
def test_verdicts(tmp_path, deltas, verdict, unmet):
    a = make_run(tmp_path / "a", "a", flat(len(deltas), 0.5))
    b = make_run(tmp_path / "b", "b", {f"p{i}": [0.5 + d] for i, d in enumerate(deltas)})
    result = evaluate_gate(a, b)
    assert result.verdict == verdict
    assert not result.promoted
    assert unmet <= set(failed(result))


def test_inconclusive_says_what_would_settle_it(tmp_path):
    a = make_run(tmp_path / "a", "a", flat(20, 0.5))
    b = make_run(tmp_path / "b", "b", {f"p{i}": [0.9 if i % 2 else 0.2] for i in range(20)})
    detail = next(c.detail for c in evaluate_gate(a, b).conditions if c.name == "uplift is real")
    assert "usually detects a change of" in detail
    assert "is above 0 would take about" in detail


def test_a_category_regression_blocks_an_overall_win(tmp_path):
    def category(i):
        return "small" if i == "p0" else "weak" if int(i[1:]) < 7 else "strong"

    base = make_run(tmp_path / "a", "a", flat(40, 0.5), category=category)
    scores = {i: [0.3 if category(i) == "weak" else 0.9] for i in flat(40, 0)}
    result = evaluate_gate(base, make_run(tmp_path / "b", "b", scores, category=category))
    assert result.comparison.uplift > 0.05
    assert failed(result) == ["no category regresses"]
    assert result.verdict == "worse", "six prompts that all fell are not noise"
    assert result.comparison.categories["weak"].regressed
    assert any("small has only 1 prompt" in w for w in result.warnings)


def test_a_small_category_regression_blocks_but_is_not_called_worse(tmp_path):
    def category(i):
        return "small" if int(i[1:]) < 2 else "strong"

    base = make_run(tmp_path / "a", "a", flat(40, 0.5), category=category)
    scores = {i: [0.3 if category(i) == "small" else 0.9] for i in flat(40, 0)}
    result = evaluate_gate(base, make_run(tmp_path / "b", "b", scores, category=category))
    assert not result.promoted
    assert result.verdict == "inconclusive"
    assert any("too few to tell from noise" in r for r in result.reasons)


@pytest.mark.parametrize(
    ("change", "condition", "text"),
    [
        ({"max_tokens": 128}, "same scoring conditions", "max_tokens 64 against 128"),
        ({"temperature": 1.0}, "same scoring conditions", "temperature"),
        (
            {"judge": JudgeIdentity(model="j", rubric="r", rubric_sha256="0" * 64)},
            "same scoring conditions",
            "judge none against j",
        ),
    ],
)
def test_incomparable_runs_are_invalid(tmp_path, change, condition, text):
    a = make_run(tmp_path / "a", "a", flat(20, 0.5))
    result = evaluate_gate(a, make_run(tmp_path / "b", "b", flat(20, 0.9), **change))
    assert (result.promoted, result.verdict) == (False, "invalid")
    assert failed(result) == [condition]
    assert any(text in r for r in result.reasons)


def test_a_different_seed_is_fine(tmp_path):
    a = make_run(tmp_path / "a", "a", flat(20, 0.5))
    assert evaluate_gate(a, make_run(tmp_path / "b", "b", flat(20, 0.9), seed=7)).promoted


def test_different_prompts_or_samples_are_invalid(tmp_path):
    a = make_run(tmp_path / "a", "a", flat(20, 0.5))
    fewer = evaluate_gate(a, make_run(tmp_path / "b", "b", flat(19, 0.9)))
    assert fewer.verdict == "invalid"
    twice = make_run(tmp_path / "c", "c", {i: [0.9, 0.9] for i in flat(20, 0)}, samples=2)
    assert failed(evaluate_gate(a, twice)) == ["same prompts and samples"]
    edited = make_run(tmp_path / "d", "d", flat(20, 0.9))
    edited.manifest.prompts["p3"] = "changed"
    assert "1 prompt(s) differ" in " ".join(evaluate_gate(a, edited).reasons)


@pytest.mark.parametrize("kind", ["judge", "missing"])
def test_gaps_block_promotion_even_if_the_manifest_claims_completion(tmp_path, kind):
    a = make_run(tmp_path / "a", "a", flat(20, 0.5))
    b = make_run(tmp_path / "b", "b", flat(20, 0.9))
    rows = b.rows[:-1]
    if kind == "judge":
        error = {"error": {"kind": "judge", "message": "x"}}
        rows.append(b.rows[-1].model_copy(update={"score": None, "detail": error}))
    broken = ScoredRun(b.path, b.manifest, rows)
    result = evaluate_gate(a, broken)
    assert result.verdict == "invalid"
    assert failed(result) == ["complete runs"]
    assert kind in result.reasons[0]


def test_misuse_is_reported(tmp_path):
    a = make_run(tmp_path / "a", "a", flat(20, 0.5))
    with pytest.raises(ConfigError, match="same run"):
        evaluate_gate(a, a)
    other = make_run(tmp_path / "b", "b", {f"q{i}": [1.0] for i in range(20)})
    with pytest.raises(DataError, match="no scored prompt in common"):
        evaluate_gate(a, other)


def noisy(rng, difficulty, shift=0.0):
    """Five pass/fail samples per prompt, as a real run would produce."""
    return {
        i: [float(rng.random() < min(1.0, p + shift)) for _ in range(5)]
        for i, p in difficulty.items()
    }


@pytest.mark.parametrize(("shift", "low", "high"), [(0.0, 0.0, 0.05), (0.2, 0.75, 1.0)])
def test_promotion_rate(tmp_path, shift, low, high):
    """Identical models rarely pass (2.5% nominal); a large real improvement usually does."""
    rng = random.Random(11)
    promoted = 0
    trials = 200
    for _ in range(trials):
        difficulty = {f"p{i}": rng.uniform(0.2, 0.8) for i in range(40)}
        a = make_run(tmp_path / "a", "a", noisy(rng, difficulty), samples=5)
        b = make_run(tmp_path / "b", "b", noisy(rng, difficulty, shift), samples=5)
        promoted += evaluate_gate(a, b, resamples=FAST).promoted
    assert low <= promoted / trials <= high
